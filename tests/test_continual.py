"""Step 7: label maturity, the model registry, drift alarms, shadow promotion and rollback, on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from aegis.continual import (LABEL_END, Cusum, Policy, PromotionError, Registry, TamperError, VolModel, fit_vol,
                             lifecycle, matured, qlike_rows)
from aegis.models import HAR

TICKERS = ["A", "B", "C", "D"]
BREAK = pd.Timestamp("2017-07-03")


def market(seed=0, jump=3.0, days=520):
    """Variance proportional to the weekly HAR term, multiplied by `jump` from BREAK on."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=days)
    d = np.repeat(dates, len(TICKERS))
    n = len(d)
    har = np.exp(rng.normal(np.log(2e-4), 0.5, (n, 3)))
    level = np.where(d >= BREAK, jump, 1.0)
    rv = har[:, 1] * 5 * level * np.exp(rng.normal(0, 0.3, n))
    ends = dates[np.minimum(np.arange(days) + 6, days - 1)]
    end = np.repeat(np.where(np.arange(days) + 6 < days, ends, pd.NaT), len(TICKERS))
    return pd.DataFrame(dict(date=d, ticker=np.tile(TICKERS, days), har_d=har[:, 0], har_w=har[:, 1], har_m=har[:, 2],
                             y_rv_5=rv, y_ret_5=rng.normal(0, 1, n) * np.sqrt(rv), label_end_5=pd.to_datetime(end)))


FAST = dict(cooldown=20, shadow=10, window=20, min_tickers=3)


def test_matured_rows_exclude_labels_that_end_on_the_decision_day():
    p = market(days=40)
    asof = p.date.unique()[20]
    m = matured(p, asof)
    assert (m[LABEL_END] < asof).all() and len(m) > 0
    assert not (m[LABEL_END] == asof).any()
    assert p[(p[LABEL_END] == asof)].shape[0] > 0  # such rows exist and were left out


def test_vol_model_matches_har_and_round_trips():
    p = market(days=200)
    m = VolModel.fit(p)
    np.testing.assert_allclose(m.predict(p), HAR().fit(p, "y_rv_5").predict(p), rtol=1e-12)
    assert VolModel.from_bytes(m.to_bytes()) == m


def test_registry_tracks_the_champion_and_refuses_bad_moves(tmp_path):
    r = Registry(tmp_path / "reg.jsonl")
    r.register("a", b"1")
    r.register("b", b"2")
    r.promote("a", "2020-01-02")
    assert r.champion() == "a"
    with pytest.raises(PromotionError):
        r.register("a", b"3")
    with pytest.raises(PromotionError):
        r.promote("zzz", "2020-01-03")
    with pytest.raises(PromotionError):
        r.rollback("b", "2020-01-03")  # b was never champion
    r.reject("b", "2020-01-03")
    with pytest.raises(PromotionError):
        r.promote("b", "2020-01-04")
    r.register("c", b"4")
    r.promote("c", "2020-01-05")
    r.rollback("a", "2020-01-06")
    assert r.champion() == "a" and r.load("a") == b"1"


def test_registry_detects_tampering(tmp_path):
    r = Registry(tmp_path / "reg.jsonl")
    r.register("a", b"weights")
    r.promote("a", "2020-01-02")
    sha = r.models()["a"]["sha256"]
    (r.store / f"{sha}.bin").write_bytes(b"other weights")
    with pytest.raises(TamperError):
        r.load("a")
    text = r.path.read_text(encoding="utf-8")
    r.path.write_text(text.replace('"2020-01-02"', '"2020-01-09"'), encoding="utf-8")
    with pytest.raises(TamperError):
        r.champion()


def test_cusum_alarms_on_a_shift_only():
    c = Cusum()
    assert not any(c.update(0.0) for _ in range(1000))
    up, down = Cusum(), Cusum()
    assert any(up.update(1.5) for _ in range(6))
    assert any(down.update(-1.5) for _ in range(6))


@pytest.mark.parametrize("retrain,count", [("never", 1), ("yearly", 2), ("monthly", 18)])
def test_scheduled_policies_are_point_in_time(retrain, count, tmp_path):
    p = market()
    reg = Registry(tmp_path / "reg.jsonl")
    rows, events = lifecycle(p, Policy(retrain, retrain, min_tickers=3), "2016-07-01", "2017-12-29", reg)
    models = reg.models()
    assert len(models) == count
    for mid, rec in models.items():
        assert pd.Timestamp(rec["last_label"]) < pd.Timestamp(rec["trained_at"])  # trained on matured labels only
    trained = rows.model.map({m: pd.Timestamp(r["trained_at"]) for m, r in models.items()})
    assert (trained <= rows.date).all()  # no forecast comes from a model trained later
    assert reg.champion() == rows.model.iloc[-1]


def test_drift_retrain_is_promoted_after_a_break_and_helps(tmp_path):
    p = market()
    reg = Registry(tmp_path / "reg.jsonl")
    frozen, _ = lifecycle(p, Policy("never", "never", min_tickers=3), "2016-07-01", "2017-12-29", Registry(tmp_path / "f.jsonl"))
    rows, events = lifecycle(p, Policy("drift", "drift", **FAST), "2016-07-01", "2017-12-29", reg)
    after = [pd.Timestamp(e["day"]) for e in events if e["event"] == "alarm" and pd.Timestamp(e["day"]) > BREAK]
    assert after and after[0] < BREAK + pd.Timedelta(days=60)  # the break is caught within about two months
    promoted = [pd.Timestamp(e["model"].split("@")[1]) for e in events if e["event"] == "promoted"]
    assert any(t > BREAK for t in promoted)
    late = rows.date > BREAK + pd.Timedelta(days=120)
    assert qlike_rows(rows.y_rv_5[late], rows.pred[late]).mean() < qlike_rows(frozen.y_rv_5[late], frozen.pred[late]).mean()
    assert reg.champion() == rows.model.iloc[-1]


class Broken:
    """Forecasts a tenth of the variance."""

    def __init__(self, base, factor=0.1, after=None):
        self.base, self.factor, self.after = base, factor, after

    def predict(self, df):
        bad = np.ones(len(df), bool) if self.after is None else (df.date >= self.after).to_numpy()
        return self.base.predict(df) * np.where(bad, self.factor, 1.0)

    def to_bytes(self):
        return self.base.to_bytes() + repr((self.factor, self.after)).encode()


def test_a_broken_challenger_is_rejected_and_never_used(tmp_path):
    p = market()
    reg = Registry(tmp_path / "reg.jsonl")
    calls = []

    def fit(train, asof):
        calls.append(asof)
        m = fit_vol(train, asof)
        return m if len(calls) == 1 else Broken(m)

    rows, events = lifecycle(p, Policy("drift", "drift", **FAST), "2016-07-01", "2017-12-29", reg, fit=fit)
    rejected = [e for e in events if e["event"] == "rejected"]
    assert len(calls) > 1 and len(rejected) == len(calls) - 1
    assert rows.model.nunique() == 1 and reg.champion() == rows.model.iloc[0]


def test_a_champion_that_goes_bad_after_promotion_is_rolled_back(tmp_path):
    p = market()
    reg = Registry(tmp_path / "reg.jsonl")
    calls = []

    def fit(train, asof):
        calls.append(asof)
        m = fit_vol(train, asof)
        if len(calls) == 1:
            return m
        return Broken(m, after=asof + pd.Timedelta(days=25))  # fine through the shadow test, bad afterwards

    rows, events = lifecycle(p, Policy("drift", "drift", **FAST), "2016-07-01", "2017-12-29", reg, fit=fit)
    rolled = [e for e in events if e["event"] == "rolled_back"]
    assert rolled, [e["event"] for e in events]
    assert rolled[0]["model"] == rows.model.iloc[0]
    assert any(r["kind"] == "rollback" for r in reg.records())
    assert reg.champion() == rows.model.iloc[-1]


def test_lifecycle_is_deterministic(tmp_path):
    p = market()
    out = []
    for k in range(2):
        reg = Registry(tmp_path / f"r{k}.jsonl")
        rows, _ = lifecycle(p, Policy("drift", "drift", **FAST), "2016-07-01", "2017-12-29", reg)
        out.append((reg.path.read_bytes(), rows.pred.to_numpy()))
    assert out[0][0] == out[1][0]
    np.testing.assert_array_equal(out[0][1], out[1][1])


def test_no_training_on_a_day_with_incomplete_data(tmp_path):
    p = market()
    gap = p.date.unique()[300:330]
    p = p[~(p.date.isin(gap) & (p.ticker != "A"))]  # a month with only one ticker
    reg = Registry(tmp_path / "reg.jsonl")
    lifecycle(p, Policy("monthly", "monthly", min_tickers=2), "2016-07-01", "2017-12-29", reg)
    trained = {pd.Timestamp(r["trained_at"]) for r in reg.models().values()}
    assert not trained & set(pd.DatetimeIndex(gap))


@pytest.mark.parametrize("retrain,first,last,resumed", [
    ("yearly", "2017-01-02", "2017-01-06", "2017-01-09"),
    ("yearly", "2017-01-02", "2017-02-03", "2017-02-06"),
    ("monthly", "2016-08-01", "2016-08-04", "2016-08-05"),
    ("monthly", "2016-08-01", "2016-09-02", "2016-09-05"),
])
def test_scheduled_training_waits_for_the_next_eligible_session(retrain, first, last, resumed, tmp_path):
    p = market()
    gap = p.date.between(first, last)
    p = p[~(gap & p.ticker.ne("A"))]
    reg = Registry(tmp_path / "scheduled.jsonl")
    lifecycle(p, Policy(retrain, retrain, min_tickers=3), "2016-07-01", "2017-12-29", reg)
    trained = [r["trained_at"] for r in reg.models().values()]
    assert resumed in trained
    assert not any(first <= d <= last for d in trained)
    assert trained.count(resumed) == 1  # crossing another period does not replay missed retrains


def test_initial_training_waits_and_leaves_earlier_forecasts_missing(tmp_path):
    p = market()
    p = p[~(p.date.between("2016-07-01", "2016-07-05") & p.ticker.ne("A"))]
    reg = Registry(tmp_path / "initial.jsonl")
    rows, events = lifecycle(p, Policy("never", "never", min_tickers=3), "2016-07-01", "2016-08-01", reg)
    early = rows.date < pd.Timestamp("2016-07-06")
    assert rows.loc[early, "model"].isna().all() and rows.loc[early, "pred"].isna().all()
    assert rows.loc[~early, "model"].notna().all() and np.isfinite(rows.loc[~early, "pred"]).all()
    assert events[0]["day"] == "2016-07-06" and events[0]["reason"] == "initial"
    assert len(reg.models()) == 1


def test_no_model_is_trained_when_every_decision_session_is_incomplete(tmp_path):
    p = market()
    p = p[~(p.date.ge("2016-07-01") & p.ticker.ne("A"))]
    reg = Registry(tmp_path / "incomplete.jsonl")
    rows, events = lifecycle(p, Policy("yearly", "yearly", min_tickers=3), "2016-07-01", "2017-12-29", reg)
    assert rows.model.isna().all() and rows.pred.isna().all()
    assert not events and not reg.models() and reg.champion() is None


@pytest.mark.parametrize("gap", ["all_unknown", "partly_unknown", "nonfinite_outcome"])
def test_unavailable_outcome_days_do_not_stop_later_drift_monitoring(gap, tmp_path):
    p = market()
    sel = p.date.eq(pd.Timestamp("2017-06-01"))
    if gap == "partly_unknown":
        sel &= p.ticker.eq("A")
    if gap == "nonfinite_outcome":
        p.loc[sel, "y_ret_5"] = np.nan
    else:
        p.loc[sel, LABEL_END] = pd.NaT
        p.loc[sel, "y_rv_5"] = 1e12  # unavailable outcomes must not enter a shadow comparison
    reg = Registry(tmp_path / "drift.jsonl")
    rows, events = lifecycle(p, Policy("drift", "drift", **FAST), "2016-07-01", "2017-12-29", reg)
    assert any(e["event"] == "alarm" and e["day"] > "2017-07-03" for e in events)
    assert np.isfinite(rows.pred).all()


def test_shadow_and_probation_use_only_complete_matured_sessions_across_gaps(tmp_path):
    p = market(days=100)
    dates = pd.DatetimeIndex(sorted(p.date.unique()))
    start = dates[20]
    p.loc[p.date.ge(start), "y_rv_5"] = .004
    p.loc[p.date.ge(start), "y_ret_5"] = .2  # a persistent coverage alarm
    policy = Policy("gap", "drift", min_tickers=3, cooldown=3, shadow=3, window=2, cusum_h=1e9)

    class Constant:
        def __init__(self, value, after=None):
            self.value, self.after = value, after

        def predict(self, frame):
            values = np.full(len(frame), self.value)
            if self.after is not None:
                values[frame.date.ge(self.after)] *= .1
            return values

        def to_bytes(self):
            return repr((self.value, self.after)).encode()

    def run(frame, name):
        fitted = {}

        def fit(train, asof):
            assert train[LABEL_END].notna().all() and train[LABEL_END].lt(asof).all()
            model = Constant(.001) if not fitted else Constant(.004, asof + pd.offsets.BDay(12))
            fitted[f"gap@{asof.date()}"] = model
            return model

        reg = Registry(tmp_path / f"{name}.jsonl")
        lifecycle(frame, policy, start, dates[-1], reg, fit=fit)
        return reg.records(), fitted

    original, _ = run(p, "a")
    first_shadow = next(r for r in original if r["kind"] == "model" and r["reason"].startswith("drift"))
    first = dates.get_loc(pd.Timestamp(first_shadow["trained_at"]))
    p.loc[p.date.eq(dates[first + 1]), LABEL_END] = pd.NaT
    p.loc[p.date.eq(dates[first + 1]), "y_rv_5"] = 1e12
    p.loc[p.date.eq(dates[first + 2]), LABEL_END] = dates[first + 15]  # known later, never early
    with_gap, _ = run(p, "b")
    promoted = next(r for r in with_gap if r["kind"] == "promote" and r["reason"] == "shadow")
    probation_first = dates.get_loc(pd.Timestamp(promoted["at"]))
    p.loc[p.date.eq(dates[probation_first + 1]), LABEL_END] = pd.NaT
    p.loc[p.date.eq(dates[probation_first + 1]), "y_rv_5"] = 1e12
    records, models = run(p, "c")
    promoted = next(r for r in records if r["kind"] == "promote" and r["reason"] == "shadow")
    rolled = next(r for r in records if r["kind"] == "rollback")

    def complete_window(first_day, decision):
        judged = []
        for d, frame in p[p.date.ge(first_day) & p.date.lt(decision)].groupby("date"):
            if (frame[LABEL_END].notna().all() and frame[LABEL_END].lt(decision).all()
                    and np.isfinite(frame[["y_rv_5", "y_ret_5"]]).all().all()):
                judged.append(d)
        assert len(judged) >= policy.shadow
        return p[p.date.isin(judged[:policy.shadow])]

    shadow_frame = complete_window(pd.Timestamp(first_shadow["trained_at"]), pd.Timestamp(promoted["at"]))
    assert not shadow_frame.date.eq(dates[first + 1]).any()
    assert not shadow_frame.date.eq(dates[first + 2]).any()
    np.testing.assert_allclose(promoted["qlike"], qlike_rows(shadow_frame.y_rv_5, models[promoted["model"]].predict(shadow_frame)).mean())
    probation_frame = complete_window(pd.Timestamp(promoted["at"]), pd.Timestamp(rolled["at"]))
    assert not probation_frame.date.eq(dates[probation_first + 1]).any()
    np.testing.assert_allclose(rolled["qlike"], qlike_rows(probation_frame.y_rv_5, models[rolled["replaced"]].predict(probation_frame)).mean())
