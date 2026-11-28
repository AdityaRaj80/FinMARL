import numpy as np
import pandas as pd

from aegis.liquidity_audit import audit_bars, compare_snapshots, recovery_decision
from audit_local_liquidity import read_year
import zipfile


def bars():
    dates = pd.bdate_range('2015-01-01', periods=252)
    return pd.DataFrame(dict(date=dates, open=100., high=102., low=98., close=101., adj_close=90., volume=1000.))


def test_full_calendar_and_dollar_volume_are_checked():
    frame = bars()
    result, _ = audit_bars(frame, frame.date)
    assert result['mechanical_pass']
    assert result['average_daily_dollar_volume_musd'] == .101
    missing, _ = audit_bars(frame.iloc[:-1], frame.date)
    assert not missing['mechanical_pass'] and missing['missing_sessions'] == 1


def test_duplicate_bad_bar_and_fractional_volume_cannot_pass():
    frame = bars()
    frame.loc[1, 'date'] = frame.date.iloc[0]
    frame.loc[2, 'close'] = 103.
    frame.loc[3, 'volume'] = 10.5
    result, _ = audit_bars(frame, bars().date)
    assert not result['mechanical_pass']
    assert result['duplicate_dates'] == result['inconsistent_ohlc_rows'] == result['fractional_volume_rows'] == 1


def test_consistent_reciprocal_split_units_preserve_dollar_volume():
    raw = bars()
    reference = raw.assign(close=raw.close / 4, volume=raw.volume * 4)
    result, _ = compare_snapshots(raw, reference)
    assert result['corroborated']
    assert result['median_close_ratio'] == 4
    assert result['median_volume_ratio'] == .25


def test_mismatched_volume_basis_is_rejected_even_with_perfect_correlation():
    raw = bars()
    reference = raw.assign(close=raw.close / 4)
    result, _ = compare_snapshots(raw, reference)
    assert not result['corroborated']
    assert result['median_dollar_volume_ratio'] == 4


def test_archive_member_without_2015_data_has_an_empty_typed_frame(tmp_path):
    path = tmp_path / 'tiny.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('full_history/A.csv', 'date,close,volume\n2016-01-04,10,100\n')
    with zipfile.ZipFile(path) as archive:
        frame = read_year(archive, 'full_history/A.csv')
    assert frame.empty and {'date', 'close', 'volume'}.issubset(frame)


def test_share_class_rule_overrides_even_a_corroborated_series():
    assert recovery_decision('DISCK', True, True, {'DISCK'}) == 'exclude_duplicate_share_class'


def test_later_bankruptcy_is_not_a_reason_to_discard_2015_liquidity():
    assert recovery_decision('CHK', True, False, set()) == 'provisional_liquidity_only'
