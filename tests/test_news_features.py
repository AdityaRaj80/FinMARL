import numpy as np
import pandas as pd

from aegis.news import eligible_headlines, event_type, random_text_embeddings, session_features, shuffle_features, text_hash


def articles():
    d = pd.Timestamp('2022-01-03')
    return pd.DataFrame(dict(news_id=['1:A', '1:A', '2:A'], article_id=['1', '1', '2'], ticker='A', source='alpaca',
        is_canonical=True, headline=['A earnings beat', 'A earnings beat', 'A bad news'],
        eligible_session=d, eligible_at_utc=pd.Timestamp('2022-01-03 22:00Z'),
        published_utc=pd.Timestamp('2022-01-03 19:00Z'), updated_utc=pd.to_datetime(['2022-01-03 20:00Z',
        '2022-01-03 20:00Z', '2022-01-04 20:00Z']), hindsight_title=False, relevance='headline'))


def test_late_edits_and_duplicates_do_not_enter_features():
    out = eligible_headlines(articles(), '2022-12-31')
    assert len(out) == 1
    assert out.event.iloc[0] == 'earnings'
    assert text_hash('a', 'rev1') != text_hash('a', 'rev2')


def test_no_news_is_explicit_and_future_articles_do_not_change_past():
    a = eligible_headlines(articles(), '2022-12-31').assign(p_pos=0.8, p_neg=0.1, p_neu=0.1)
    days = pd.bdate_range('2022-01-03', periods=8)
    out = session_features(a, days, ['A', 'B'])
    assert out.query("ticker == 'B'").news_own_missing.eq(1).all()
    extra = a.assign(news_id='3:A', article_id='3', eligible_session=days[-1])
    later = session_features(pd.concat([a, extra]), days, ['A', 'B'])
    pd.testing.assert_frame_equal(out[out.date < days[-1]], later[later.date < days[-1]])


def test_time_control_never_draws_a_future_row():
    frame = pd.DataFrame(dict(ticker='A', date=pd.bdate_range('2020-01-01', periods=80), value=np.arange(80)))
    out = shuffle_features(frame, ['value'], 'time', 0)
    assert (out.value.iloc[1:] < frame.value.iloc[1:]).all()


def test_null_text_vectors_are_unchanged_by_future_vocabulary():
    before = random_text_embeddings(['b', 'd', 'b'], 32, 7)
    after = random_text_embeddings(['a', 'b', 'd', 'b'], 32, 7)
    np.testing.assert_array_equal(before, after[[1, 2, 3]])
    assert not np.array_equal(before, random_text_embeddings(['b', 'd', 'b'], 32, 8))


def test_source_hindsight_and_edit_options_change_the_selected_articles():
    a = articles().iloc[[0, 2]].copy()
    a.loc[a.index[0], 'hindsight_title'] = True
    a['source'] = 'fnspid'
    assert eligible_headlines(a, '2022-12-31').empty
    assert eligible_headlines(a, '2022-12-31', source='fnspid').empty
    assert len(eligible_headlines(a, '2022-12-31', source='fnspid', strict=False,
                                 exclude_updates_after_decision=False)) == 2
