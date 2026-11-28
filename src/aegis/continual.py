"""Continual learning (docs/PROJECT_STATUS.md §3.10, gate A0).

  matured()   label maturity: a 5-day outcome is usable only once its window has closed
  Registry    every model, promotion, rejection and rollback in one write-once, hash-chained ledger
  Cusum       drift alarm on matured forecast errors
  lifecycle() runs a retraining policy day by day: scheduled retrains replace the champion; drift retrains
              go through a shadow test first, and a promoted challenger that then does worse is rolled back

The callers choose the period; nothing here reads 2023. MARL can never promote a model.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from aegis.models import HAR, VARIANCE_FLOOR
from aegis.retrieval.evidence import Ledger, verify_ledger

LABEL_END, RV, RET = "label_end_5", "y_rv_5", "y_ret_5"
Z90 = 1.645


def matured(panel, asof, label_end=LABEL_END):
    """Rows whose outcome is known at the 17:00 decision on asof (the same strict rule as fold_frames)."""
    end = panel[label_end]
    return panel[end.notna() & (end < pd.Timestamp(asof))]


def data_hash(df, cols):
    return hashlib.sha256(pd.util.hash_pandas_object(df[cols], index=False).to_numpy().tobytes()).hexdigest()[:16]


def qlike_rows(y, h):
    r = np.clip(np.asarray(y, float), VARIANCE_FLOOR, None) / np.asarray(h, float)
    return r - np.log(r) - 1


class TamperError(RuntimeError):
    pass


class PromotionError(RuntimeError):
    pass


@dataclass(frozen=True)
class VolModel:
    """A fitted pooled log-HAR, small enough to store as JSON. predict() equals HAR.predict()."""

    coef: tuple
    intercept: float
    scale: float

    @classmethod
    def fit(cls, df, target=RV):
        lr, scale = HAR().fit(df, target).models[None]
        return cls(tuple(float(c) for c in lr.coef_), float(lr.intercept_), float(scale))

    def predict(self, df):
        return np.exp(HAR._x(df) @ np.asarray(self.coef) + self.intercept) * self.scale

    def to_bytes(self):
        return json.dumps(dict(coef=self.coef, intercept=self.intercept, scale=self.scale), sort_keys=True).encode()

    @classmethod
    def from_bytes(cls, b):
        d = json.loads(b)
        return cls(tuple(d["coef"]), d["intercept"], d["scale"])


class Registry:
    """Models and every promotion, rejection and rollback, in one write-once, hash-chained ledger.

    The champion is whatever the last promote or rollback record names, so a switch is one append and
    there is no second pointer to fall out of step. Artifacts are stored by content hash, checked on load.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.ledger = Ledger(self.path)
        self.store = self.path.with_suffix("")
        self.store.mkdir(parents=True, exist_ok=True)

    def records(self):
        if not verify_ledger(self.path):
            raise TamperError(f"{self.path} fails its hash chain")
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines()]

    def models(self):
        return {r["model"]: r for r in self.records() if r["kind"] == "model"}

    def register(self, model, artifact, **meta):
        if model in self.models():
            raise PromotionError(f"{model} is already registered")
        sha = hashlib.sha256(artifact).hexdigest()
        (self.store / f"{sha}.bin").write_bytes(artifact)
        return self.ledger.append(dict(kind="model", model=model, sha256=sha, **meta))

    def load(self, model):
        rec = self.models()[model]
        data = (self.store / f"{rec['sha256']}.bin").read_bytes()
        if hashlib.sha256(data).hexdigest() != rec["sha256"]:
            raise TamperError(f"{model}: stored artifact does not match its registry hash")
        return data

    def champion(self):
        cur = None
        for r in self.records():
            if r["kind"] in ("promote", "rollback"):
                cur = r["model"]
        return cur

    # ponytail: check-then-append is not atomic across processes; fine for one lifecycle per registry
    def _event(self, kind, model, at, **why):
        recs = self.records()
        if not any(r["kind"] == "model" and r["model"] == model for r in recs):
            raise PromotionError(f"{model} is not registered")
        if kind == "promote" and any(r["kind"] == "reject" and r["model"] == model for r in recs):
            raise PromotionError(f"{model} was rejected and can't be promoted")
        if kind == "rollback" and not any(r["kind"] == "promote" and r["model"] == model for r in recs):
            raise PromotionError(f"{model} was never champion, so it can't be rolled back to")
        return self.ledger.append(dict(kind=kind, model=model, at=str(pd.Timestamp(at).date()), **why))

    def promote(self, model, at, **why):
        return self._event("promote", model, at, **why)

    def reject(self, model, at, **why):
        return self._event("reject", model, at, **why)

    def rollback(self, model, at, **why):
        return self._event("rollback", model, at, **why)


class Cusum:
    """Two-sided CUSUM on standardised errors; resets after an alarm."""

    def __init__(self, k=0.5, h=5.0):
        self.k, self.h = k, h
        self.pos = self.neg = 0.0

    def update(self, z):
        self.pos = max(0.0, self.pos + z - self.k)
        self.neg = max(0.0, self.neg - z - self.k)
        if self.pos > self.h or self.neg > self.h:
            self.pos = self.neg = 0.0
            return True
        return False


@dataclass(frozen=True)
class Policy:
    name: str
    retrain: str            # "never", "yearly", "monthly" or "drift"
    cusum_k: float = 0.5
    cusum_h: float = 5.0
    stride: int = 5                # the CUSUM sees every 5th matured day, so its 5-day errors don't overlap
    coverage_floor: float = 0.80   # rolling 90%-interval coverage below this is an alarm
    window: int = 63               # matured sessions in the coverage window
    cooldown: int = 63             # sessions between drift retrains
    shadow: int = 21               # matured sessions a challenger (or a new champion) is judged on
    min_tickers: int = 20          # fewer rows on a day means incomplete data: no training that day


def fit_vol(train, asof):
    return VolModel.fit(train)


def lifecycle(panel, policy, start, end, registry, fit=fit_vol):
    """Run policy over the sessions in [start, end]. fit(train_rows, asof) -> model with predict(df) and to_bytes().

    Returns (rows, events): the evaluated rows with the champion's forecast in column "pred" and the model
    that made it in "model"; and a list of what happened (trained, promoted, rejected, rolled back, alarms).
    Before the first sufficiently complete session, model/pred are missing: no model is trained or used.
    Scheduled training waits for the first eligible session in a new period. Shadow and probation windows
    count complete, matured forecast sessions, excluding unknown outcomes rather than blocking later days.
    """
    rows = panel[panel.date.between(pd.Timestamp(start), pd.Timestamp(end))].reset_index(drop=True)
    days = pd.DatetimeIndex(sorted(rows.date.unique()))
    day = days.get_indexer(rows.date)
    n_day = rows.groupby(day).ticker.nunique().reindex(range(len(days)), fill_value=0).to_numpy()
    label_end = pd.to_datetime(rows[LABEL_END])
    day_end = pd.DatetimeIndex(label_end.groupby(day).max().reindex(range(len(days))))
    y, ret = rows[RV].to_numpy(), rows[RET].to_numpy()
    known_rows = label_end.notna().to_numpy() & np.isfinite(y) & np.isfinite(ret)
    known_days = pd.Series(known_rows).groupby(day).all().reindex(range(len(days)), fill_value=False).to_numpy()
    known_days = known_days & (n_day >= policy.min_tickers)
    preds, ref, events = {}, {}, []

    def train(i, reason):
        asof = days[i]
        tr = matured(panel, asof)
        m = fit(tr, asof)
        mid = f"{policy.name}@{asof.date()}"
        registry.register(mid, m.to_bytes(), trained_at=str(asof.date()), train_rows=len(tr),
                          last_label=str(tr[LABEL_END].max().date()), data=data_hash(tr, ["date", "ticker", RV]),
                          reason=reason)
        preds[mid] = m.predict(rows)
        bias = pd.Series(np.log(np.clip(tr[RV].to_numpy(), VARIANCE_FLOOR, None) / m.predict(tr))).groupby(
            tr.date.to_numpy()).mean()
        ref[mid] = (bias.mean(), bias.std())
        events.append(dict(day=str(asof.date()), event="trained", model=mid, reason=reason))
        return mid

    def promote(mid, i, **why):
        registry.promote(mid, days[i], **why)
        events.append(dict(day=str(days[i].date()), event="promoted", model=mid, **why))

    champ_by_day = np.full(len(days), None, dtype=object)
    champ = None
    cusum = Cusum(policy.cusum_k, policy.cusum_h)
    hits = []                            # coverage hits of complete, matured forecast sessions
    processed = np.zeros(len(days), dtype=bool)
    scored = np.zeros(len(days), dtype=bool)
    shadow = probation = None            # (model, first day index)
    last_train = None
    last_period = None

    def period(d):
        return (d.year, d.month) if policy.retrain == "monthly" else d.year

    def judged_days(first):
        return np.flatnonzero(scored & (np.arange(len(days)) >= first))[:policy.shadow]

    def mean_qlike(mid, judged):
        sel = np.isin(day, judged)
        return float(qlike_rows(y[sel], preds[mid][sel]).mean())

    for i, d in enumerate(days):
        if n_day[i] >= policy.min_tickers:
            if champ is None:
                champ = train(i, "initial")
                promote(champ, i, reason="initial")
                last_train, last_period = i, period(d)
            elif policy.retrain in ("yearly", "monthly") and period(d) != last_period:
                champ = train(i, "scheduled")
                promote(champ, i, reason="scheduled")
                last_train, last_period = i, period(d)

        alarm = None
        ready = np.flatnonzero(~processed & known_days & (day_end < d) & (np.arange(len(days)) < i))
        for j in ready:
            processed[j] = True
            used = champ_by_day[j]
            if used is None:
                continue
            scored[j] = True
            sel = day == j
            e = float(np.mean(np.log(np.clip(y[sel], VARIANCE_FLOOR, None) / preds[used][sel])))
            mu, sd = ref[used]
            if j % policy.stride == 0 and np.isfinite(sd) and sd > 0 and cusum.update((e - mu) / sd):
                alarm = alarm or "bias"
            hits.append(float(np.mean(np.abs(ret[sel]) <= Z90 * np.sqrt(preds[used][sel]))))
            if len(hits) >= policy.window and np.mean(hits[-policy.window:]) < policy.coverage_floor:
                alarm = alarm or "coverage"
        if alarm:
            events.append(dict(day=str(d.date()), event="alarm", kind=alarm, model=champ))

        if shadow and len(judged_days(shadow[1])) == policy.shadow:
            mid, first = shadow
            judged = judged_days(first)
            c, b = mean_qlike(mid, judged), mean_qlike(champ, judged)
            if c < b:
                probation = (champ, i)          # the old champion stays in shadow as the fallback
                promote(mid, i, reason="shadow", qlike=c, champion_qlike=b)
                champ = mid
            else:
                registry.reject(mid, d, reason="shadow", qlike=c, champion_qlike=b)
                events.append(dict(day=str(d.date()), event="rejected", model=mid, qlike=c, champion_qlike=b))
            shadow = None
        elif probation and len(judged_days(probation[1])) == policy.shadow:
            old, first = probation
            judged = judged_days(first)
            c, b = mean_qlike(champ, judged), mean_qlike(old, judged)
            if c > b:
                registry.rollback(old, d, reason="probation", qlike=c, fallback_qlike=b, replaced=champ)
                events.append(dict(day=str(d.date()), event="rolled_back", model=old, replaced=champ, qlike=c,
                                   fallback_qlike=b))
                champ = old
            probation = None

        if i and champ_by_day[i - 1] != champ:  # a new champion starts its drift statistics afresh
            cusum, hits = Cusum(policy.cusum_k, policy.cusum_h), []
        if champ is not None and policy.retrain == "drift" and alarm and not shadow and not probation and \
                i - last_train >= policy.cooldown and n_day[i] >= policy.min_tickers:
            shadow = (train(i, f"drift: {alarm}"), i)
            last_train = i
        champ_by_day[i] = champ

    rows["model"] = champ_by_day[day]
    rows["pred"] = [preds[m][k] if pd.notna(m) else np.nan for k, m in enumerate(rows.model)]
    return rows, events
