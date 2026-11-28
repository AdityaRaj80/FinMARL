"""Calibrate with prior completed development folds; 2019 is an explicit identity warm-up."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aegis.calibration import ScaleCalibration, expected_sharpe, student_std
from aegis.data import PROCESSED, check_dev_cutoff, load_prices, load_riskfree
from aegis.features import make_labels


def available_annual_yield(rf, decision_dates):
    """Use the previous session's quote as the conservative availability rule.

    The frozen FRED table has observation dates, not verified release timestamps
    or real-time vintages. Its current-day quote is therefore not assumed to have
    arrived before the 17:00 decision. This does not change backtest cash accrual.
    """
    return rf.rf_annual.sort_index().shift(1).reindex(decision_dates).to_numpy()


def calibrate(frame, names, rf, sessions):
    """A fold can use only scored residuals whose labels finish before it begins."""
    out = frame.copy()
    check_dev_cutoff(out.date.max())
    rows = []
    for name in names:
        out[f"{name}_cal_scale"] = np.nan
        for fold, g in out.groupby("fold"):
            history = out[out.scored & (out.label_end_5 < g.date.min()) & (out.date < g.date.min())]
            cal = ScaleCalibration.fit(history.y_ret_5, history[f"{name}_mu"], history[f"{name}_sigma"],
                                       history[f"{name}_nu"]) if history.date.nunique() >= 126 else ScaleCalibration()
            out.loc[g.index, f"{name}_cal_scale"] = g[f"{name}_sigma"] * cal.multiplier
            rows.append(dict(model=name, fold=int(fold), multiplier=cal.multiplier, calibration_rows=cal.rows,
                             calibration_last_label=str(history.label_end_5.max().date()) if cal.rows else None,
                             first_prediction=str(g.date.min().date())))
        scale, nu = out[f"{name}_cal_scale"], out[f"{name}_nu"]
        out[f"{name}_cal_std"] = student_std(scale, nu)
        # Use a conservative quote already observed before t, plus the known session calendar.
        pos = sessions.get_indexer(out.date)
        valid = (pos >= 0) & (pos + 6 < len(sessions))
        days = np.full(len(out), np.nan)
        days[valid] = (sessions[pos[valid] + 6] - sessions[pos[valid] + 1]).days
        known_yield = available_annual_yield(rf, out.date)
        rf_log = np.log1p(known_yield * days / 365)
        out[f"{name}_expected_log_sharpe"] = expected_sharpe(out[f"{name}_mu"], scale, nu, rf_log)
    return out, pd.DataFrame(rows)


def score(frame, names):
    rows = []
    for fold, g in [("all", frame[frame.scored]), *frame[frame.scored].groupby("fold")]:
        for name in names:
            for variant, col in [("raw", f"{name}_sigma"), ("calibrated", f"{name}_cal_scale")]:
                mu, scale, nu = (g[c].to_numpy() for c in (f"{name}_mu", col, f"{name}_nu"))
                half = stats.t.ppf(0.95, nu) * scale
                rows.append(dict(model=name, fold=fold, variant=variant, rows=len(g),
                                 nll=-stats.t.logpdf(g.y_ret_5, df=nu, loc=mu, scale=scale).mean(),
                                 coverage_90=(np.abs(g.y_ret_5 - mu) <= half).mean(), interval_width_90=(2 * half).mean()))
    return pd.DataFrame(rows)


def rolling_conformal(frame, names, window_sessions=252, min_sessions=126):
    """Past-only empirical 90% interval scaling, updated at each decision.

    Uses only matured labels of genuinely out-of-sample predictions. A year of
    residuals limits stale regime history. Cross-stock and overlapping residuals
    are dependent, so no exchangeability/finite-sample coverage guarantee is made.
    """
    out = frame.copy()
    check_dev_cutoff(out.date.max())
    audit = []
    for name in names:
        out[f"{name}_cal_scale"] = out[f"{name}_sigma"].astype(float)
        ratio = (out.y_ret_5 - out[f"{name}_mu"]).abs() / (out[f"{name}_sigma"] * stats.t.ppf(0.95, out[f"{name}_nu"]))
        for date, idx in out.groupby("date").groups.items():
            history = out[out.scored & (out.date < date) & (out.label_end_5 < date)]
            dates = np.sort(history.date.unique())[-window_sessions:]
            history = history[history.date.isin(dates)]
            if len(dates) < min_sessions:
                factor = 1.0
            else:
                q = min(1., np.ceil((len(history) + 1) * 0.9) / len(history))
                factor = max(1e-6, float(ratio.loc[history.index].quantile(q, interpolation="higher")))
            out.loc[idx, f"{name}_cal_scale"] = out.loc[idx, f"{name}_sigma"] * factor
            audit.append(dict(model=name, date=str(date.date()), multiplier=factor, calibration_rows=len(history),
                              calibration_sessions=len(dates), last_label=str(history.label_end_5.max().date()) if len(history) else None,
                              active=len(dates) >= min_sessions))
        out[f"{name}_cal_std"] = student_std(out[f"{name}_cal_scale"], out[f"{name}_nu"])
    return out, pd.DataFrame(audit)


def main():
    frame = pd.read_parquet(PROCESSED / "forecaster_oos.parquet")
    check_dev_cutoff(frame.date.max())
    px = load_prices()
    labels = make_labels(px, horizons=(5,))[["date", "ticker", "label_end_5"]]
    frame = frame.merge(labels, on=["date", "ticker"], validate="one_to_one")
    for name in ["lgbm", "har"]:
        frame[f"{name}_mu"] = 0.0
        frame[f"{name}_nu"] = 6.0
        variance = frame["lgbm_vol" if name == "lgbm" else "har_pooled"]
        frame[f"{name}_sigma"] = np.sqrt(variance * 4 / 6)
    names = ["tft", "lgbm", "har"]
    out, fits = calibrate(frame, names, load_riskfree(), pd.DatetimeIndex(sorted(px.date.unique())))
    destination = ROOT / "reports" / "calibration"
    destination.mkdir(parents=True, exist_ok=True)
    scores = score(out, names).assign(method="prior_fold_nll")
    rolling, rolling_fits = rolling_conformal(frame, names)
    # Use the same decision-time risk-free/cost numerator; only the scale changes.
    for name in names:
        rolling[f"{name}_expected_log_sharpe"] = (out[f"{name}_expected_log_sharpe"]
            * out[f"{name}_cal_std"] / rolling[f"{name}_cal_std"])
    scores = pd.concat([scores, score(rolling, names).assign(method="rolling_conformal")], ignore_index=True)
    scores.round(6).to_csv(destination / "scores.csv", index=False)
    fits.to_csv(destination / "parameters.csv", index=False)
    rolling_fits.to_csv(destination / "rolling_parameters.csv", index=False)
    out.to_parquet(PROCESSED / "prior_fold_calibrated_oos.parquet", index=False)
    rolling.to_parquet(PROCESSED / "calibrated_oos.parquet", index=False)
    summary = rolling.groupby("fold")[[f"{n}_expected_log_sharpe" for n in names]].agg(["mean", "std", "min", "max"])
    summary.round(5).to_csv(destination / "expected_sharpe_summary.csv")
    (destination / "method.json").write_text(json.dumps(dict(method="rolling 252-session empirical interval scaling; 126-session minimum",
        comparison="prior completed folds, pooled Student-t scale NLL (initial diagnostic; did not improve TFT)",
        first_fold="identity until 126 unique sessions of out-of-sample labels mature", frozen_test_read=False,
        status="rolling method added after the pooled diagnostic; development research, no holdout validation",
        expected_sharpe="log-return approximation, Student-t std, previous-session yield, 5 bps per side"), indent=2))
    print(scores[(scores.fold == "all") | ((scores.fold == 2022) & (scores.model == "tft"))].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
