"""Adversarial regressions identified by the independent data jury."""

import pandas as pd
import pytest

from build_news import cross_source_dups
from build_universe import attach_historical_sectors, select
from review_dates import REVIEW_COLUMNS, restore_reviews, review_keys


def stories():
    return pd.DataFrame(dict(news_id=["f:A", "a:A"], source=["fnspid", "alpaca"], ticker="A",
        headline="A sufficiently long matching earnings headline",
        published_utc=pd.to_datetime(["2020-01-02T00:00Z", "2020-01-04T10:00Z"]),
        updated_utc=pd.to_datetime([None, "2020-01-04T10:00Z"], utc=True),
        eligible_at_utc=pd.to_datetime(["2020-01-03T22:00Z", "2020-01-06T22:00Z"])))


def test_future_alpaca_arrival_cannot_remove_a_past_fnspid_story():
    frame = stories()
    before = cross_source_dups(frame.iloc[:1].copy())
    after = cross_source_dups(frame.copy())
    assert before.is_canonical.iloc[0]
    assert after.is_canonical.iloc[0]
    assert after.is_canonical.iloc[1]


def test_known_alpaca_counterpart_can_deduplicate_fnspid():
    frame = stories()
    frame.loc[1, 'published_utc'] = pd.Timestamp('2020-01-02T12:00Z')
    frame.loc[1, 'updated_utc'] = pd.Timestamp('2020-01-02T12:00Z')
    frame.loc[1, 'eligible_at_utc'] = pd.Timestamp('2020-01-02T22:00Z')
    result = cross_source_dups(frame)
    assert not result.is_canonical.iloc[0]
    assert result.dup_of.iloc[0] == 'a:A'


def test_future_edit_to_a_known_alpaca_article_cannot_remove_past_fnspid():
    frame = stories()
    frame.loc[1, 'published_utc'] = pd.Timestamp('2020-01-02T12:00Z')
    frame.loc[1, 'eligible_at_utc'] = pd.Timestamp('2020-01-02T22:00Z')
    # The stored matching headline was last edited after the Jan 3 FNSPID decision.
    frame.loc[1, 'updated_utc'] = pd.Timestamp('2020-01-04T12:00Z')
    assert cross_source_dups(frame).is_canonical.iloc[0]


def review_sample():
    result = pd.DataFrame(dict(source_file='nasdaq', canonical_ticker=['A', 'B'], original_symbol=['A', 'B'],
                              published_raw='2020-01-01', title=['A title', 'B title'], url=['https://a', 'https://b']))
    result['review_id'] = [1, 2]
    for column in REVIEW_COLUMNS:
        result[column] = ''
    result['verdict'] = 'pending_independent_source'
    return result


def test_date_evidence_stays_attached_when_sample_order_changes():
    old = review_sample()
    old.loc[0, ['verdict', 'independent_date', 'reviewer']] = ['verified', '2020-01-01', 'Reviewer']
    new = review_sample().iloc[::-1].reset_index(drop=True)
    new['review_id'] = [1, 2]
    restored = restore_reviews(new, old).set_index('canonical_ticker')
    assert restored.loc['A', 'verdict'] == 'verified'
    assert restored.loc['B', 'verdict'] == 'pending_independent_source'


def test_date_evidence_is_not_copied_to_a_replacement_article():
    old = review_sample()
    old.loc[0, 'verdict'] = 'verified'
    new = review_sample()
    new.loc[0, 'url'] = 'https://different'
    assert restore_reviews(new, old).verdict.iloc[0] == 'pending_independent_source'
    old['review_key'] = review_keys(old)
    old.loc[0, 'url'] = 'https://changed-after-review'
    with pytest.raises(ValueError, match='identity fields changed'):
        restore_reviews(new, old)


def test_legacy_current_sector_frame_cannot_select_a_new_historical_cohort():
    legacy = pd.DataFrame(dict(ticker=['A', 'B'], sector=['IT', None], days_2015=[252, 252], adv_2015_musd=[100, 90]))
    with pytest.raises(ValueError, match='Historically sourced sectors'):
        select(legacy)


def test_historical_sector_file_must_cover_former_members_and_precede_selection(tmp_path):
    frame = pd.DataFrame(dict(ticker=['A', 'B'], sector_current_snapshot=['IT', None]))
    path = tmp_path/'sectors.csv'
    labels = pd.DataFrame(dict(ticker=['A', 'B'], sector=['IT', 'Financials'], sector_as_of='2015-12-31', sector_source='Dated historical source'))
    labels.to_csv(path, index=False)
    attached = attach_historical_sectors(frame, path)
    assert attached.sector.notna().all()
    labels.loc[1, 'sector_as_of'] = '2026-01-01'
    labels.to_csv(path, index=False)
    with pytest.raises(ValueError, match='known by the selection date'):
        attach_historical_sectors(frame, path)
