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
