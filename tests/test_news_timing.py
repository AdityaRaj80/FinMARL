import numpy as np
import pandas as pd
import pytest

from audit_fnspid import eligible_session
from build_news import cross_source_dups, daily_panel
from check_alpaca_news import default_tickers
from aegis.data import universe


@pytest.mark.parametrize('timestamp,precision,expected', [
    ('2022-03-11 21:59:59Z', 'sub_hour', '2022-03-11'),  # EST
    ('2022-03-11 22:00:00Z', 'sub_hour', '2022-03-14'),
    ('2022-03-14 20:59:59Z', 'sub_hour', '2022-03-14'),  # EDT
    ('2022-03-14 21:00:00Z', 'sub_hour', '2022-03-15'),
    ('2022-07-01 23:00:01Z', 'sub_hour', '2022-07-05'),  # Friday evening, holiday Monday
    ('2022-07-04 15:00:01Z', 'sub_hour', '2022-07-05'),
    ('2022-07-01 00:00:00Z', 'midnight_utc', '2022-07-05'),
    ('2022-07-01 23:00:00Z', 'whole_hour', '2022-07-05'),
    ('2022-11-25 20:00:01Z', 'sub_hour', '2022-11-25'),  # half-day still has a 17:00 decision
    ('2022-12-30 23:00:01Z', 'sub_hour', None),
])
def test_market_calendar_boundary(timestamp, precision, expected):
    days = pd.DatetimeIndex(['2022-03-11', '2022-03-14', '2022-03-15', '2022-07-01', '2022-07-05',
                             '2022-11-25', '2022-12-30'])
    news = pd.DataFrame({'published_utc': pd.to_datetime([timestamp]), 'precision': [precision]})
    got = eligible_session(news, days).iloc[0]
    assert pd.isna(got) if expected is None else got == pd.Timestamp(expected)


def test_news_pull_default_covers_current_universe_and_aliases():
    cfg = universe()
    tickers = {t for names in cfg['universe'].values() for t in names}
    assert set(default_tickers()) == tickers | {a for a, t in cfg['aliases'].items() if t in tickers}


def test_daily_counts_ignore_cross_source_duplicates_and_mark_missing():
    d = pd.Timestamp('2022-01-03')
    news = pd.DataFrame({'ticker': ['A', 'A', 'A'], 'source': ['alpaca', 'fnspid', 'fnspid'],
                         'eligible_session': [d] * 3, 'relevance': ['headline'] * 3,
                         'is_canonical': [True, False, True]})
    out = daily_panel(news, pd.DatetimeIndex([d]), ['A', 'B']).set_index('ticker')
    assert out.loc['A', 'n_fnspid'] == 1
    assert not out.loc['A', 'news_missing'] and out.loc['B', 'news_missing']
