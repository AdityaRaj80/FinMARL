import numpy as np
import pandas as pd
import pytest

from aegis.calibration import ScaleCalibration, expected_sharpe, student_std
from calibrate_forecasts import available_annual_yield, calibrate, rolling_conformal


def test_recovers_scale_on_independent_student_sample():
    y = np.random.default_rng(42).standard_t(6, 10000) * 2
    cal = ScaleCalibration.fit(y, np.zeros_like(y), np.ones_like(y), np.full_like(y, 6))
    assert cal.multiplier == pytest.approx(2, rel=0.04)


def test_sharpe_uses_student_standard_deviation_and_round_trip_cost():
    assert student_std(1, 6) == pytest.approx(np.sqrt(1.5))
    assert expected_sharpe(0.02, 0.03, 6, 0.001, 5) < expected_sharpe(0.02, 0.03, 6, 0.001, 0)
    with pytest.raises(ValueError):
        student_std(1, 2)


def test_future_fold_targets_cannot_change_its_calibration():
    dates = pd.bdate_range('2019-01-01', '2020-12-31')
    frame = pd.DataFrame(dict(date=dates, fold=dates.year, scored=True, label_end_5=dates + pd.Timedelta(days=8),
                              y_ret_5=np.random.default_rng(0).normal(0, 0.01, len(dates)),
                              m_mu=0., m_sigma=0.01, m_nu=6.))
    rf = pd.DataFrame({'rf_annual': 0.02}, index=dates)
    a, params = calibrate(frame, ['m'], rf, dates)
    frame.loc[frame.fold == 2020, 'y_ret_5'] *= 100
    b, _ = calibrate(frame, ['m'], rf, dates)
    np.testing.assert_allclose(a.m_cal_scale, b.m_cal_scale)
    assert params.iloc[0].calibration_rows == 0
    assert params.iloc[1].calibration_last_label < params.iloc[1].first_prediction


def test_rolling_calibration_cannot_read_unmatured_or_future_outcomes():
    dates = pd.bdate_range('2019-01-01', periods=160)
    frame = pd.DataFrame(dict(date=dates, fold=2019, scored=True, label_end_5=dates + pd.Timedelta(days=8),
        y_ret_5=np.random.default_rng(8).normal(0, 0.03, len(dates)), m_mu=0., m_sigma=0.01, m_nu=6.))
    a, audit = rolling_conformal(frame, ['m'], window_sessions=30, min_sessions=10)
    shock = frame.copy()
    cutoff = dates[-15]
    shock.loc[shock.label_end_5 >= cutoff, 'y_ret_5'] *= 10000
    b, _ = rolling_conformal(shock, ['m'], window_sessions=30, min_sessions=10)
    np.testing.assert_allclose(a.loc[a.date <= cutoff, 'm_cal_scale'], b.loc[b.date <= cutoff, 'm_cal_scale'])
    active = audit[audit.active]
    assert (active.last_label < active.date).all()


def test_decision_yield_cannot_use_current_or_later_quotes():
    dates = pd.bdate_range('2020-01-01', periods=5)
    rf = pd.DataFrame({'rf_annual': [0.01, 0.02, 0.03, 0.04, 0.05]}, index=dates)
    decisions = dates[1:4]
    np.testing.assert_allclose(available_annual_yield(rf, decisions), [0.01, 0.02, 0.03])
    before = available_annual_yield(rf, dates[[2]])
    rf.loc[dates[2]:, 'rf_annual'] = 1000
    np.testing.assert_array_equal(available_annual_yield(rf, dates[[2]]), before)
