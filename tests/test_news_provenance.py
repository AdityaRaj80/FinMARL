import importlib
import json

import numpy as np
import pandas as pd
import pytest

from build_news_features import headline_options
from run_news import article_impact, ensemble_predictions, news_gate


@pytest.mark.parametrize('consumer', ['run_news', 'run_news_controls'])
@pytest.mark.parametrize('changed', ['configs/forecasters.yaml', 'data/models/tft_checkpoint.pt'])
def test_each_stop_cache_consumer_rejects_changed_config_or_checkpoint(tmp_path, monkeypatch, consumer, changed):
    module = importlib.import_module('run_news')
    read_module = importlib.import_module(consumer)
    state = {'configs/forecasters.yaml': 'config-before', 'data/models/tft_checkpoint.pt': 'weights-before'}
    monkeypatch.setattr(module, 'LOCAL', tmp_path)
    monkeypatch.setattr(module, 'stop_fingerprint', lambda year: dict(state))
    path = tmp_path / 'stop_2019.parquet'
    frame = pd.DataFrame({'value': [1.]})
    frame.to_parquet(path, index=False)
    path.with_suffix('.json').write_text(json.dumps(dict(inputs=state, output=module.file_hash(path))))
    pd.testing.assert_frame_equal(read_module.load_stop(2019), frame)
    state[changed] = 'changed'
    with pytest.raises(ValueError, match='--prepare-stop'):
        read_module.load_stop(2019)


@pytest.mark.parametrize('consumer', ['run_news', 'run_news_controls'])
def test_stop_cache_consumer_rejects_changed_payload_with_unchanged_inputs(tmp_path, monkeypatch, consumer):
    module = importlib.import_module('run_news')
    read_module = importlib.import_module(consumer)
    monkeypatch.setattr(module, 'LOCAL', tmp_path)
    monkeypatch.setattr(module, 'stop_fingerprint', lambda year: {'input': 'unchanged'})
    path = tmp_path / 'stop_2019.parquet'
    pd.DataFrame({'prediction': [1.]}).to_parquet(path, index=False)
    path.with_suffix('.json').write_text(json.dumps(dict(inputs={'input': 'unchanged'}, output=module.file_hash(path))))
    pd.DataFrame({'prediction': [99.]}).to_parquet(path, index=False)
    with pytest.raises(ValueError, match='--prepare-stop'):
        read_module.load_stop(2019)


def test_feature_config_wires_selection_switches_and_rejects_unsupported_text():
    cfg = dict(model='ProsusAI/finbert', text='headline_only', source='fnspid',
               exclude_hindsight_primary=False, exclude_updates_after_decision=False)
    assert headline_options(cfg) == dict(source='fnspid', strict=False, exclude_updates_after_decision=False)
    with pytest.raises(ValueError, match='headline_only'):
        headline_options(cfg | {'text': 'body'})


def test_impact_head_receives_the_declared_penalty(monkeypatch):
    seen = []

    class Head:
        uncertainty = 1.

        def __init__(self, tickers, embeddings, alpha):
            seen.append(alpha)

        def fit(self, frame):
            return self

        def predict(self, frame):
            return np.zeros(len(frame))

    import run_news
    monkeypatch.setattr(run_news, 'ImpactHead', Head)
    dates = pd.to_datetime(['2017-01-03', '2018-01-03'])
    articles = pd.DataFrame(dict(eligible_session=dates, ticker='A', emb_0=0., text_hash=['one', 'two']))
    panel = pd.DataFrame(dict(date=dates, ticker='A', vol_21=.02, beta=1., y_ret_5=.01,
                              label_end_5=dates + pd.Timedelta(days=8), market_y_5=.005))
    fold = {'train': ['2016-01-01', '2018-12-31'], 'val': ['2019-01-01', '2019-12-31']}
    article_impact(articles, panel, fold, pd.Timestamp('2018-01-01'), 0, alpha=17.)
    assert seen == [17.]


def test_news_output_ensemble_preserves_total_student_variance_and_checks_alignment():
    frame = pd.DataFrame(dict(model='m', seed=[0, 1], date=pd.Timestamp('2020-01-02'), ticker='A', fold=2020,
        y_ret_5=.01, y_rv_5=.001, label_end_5=pd.Timestamp('2020-01-10'), mu=[-1., 1.], sigma=1., nu=[4., 8.], rv=.1))
    out = ensemble_predictions(frame).iloc[0]
    expected_variance = ((4 / (4 - 2)) + (8 / (8 - 2))) / 2 + 1
    got_variance = out.sigma ** 2 * out.nu / (out.nu - 2)
    assert got_variance == pytest.approx(expected_variance)
    with pytest.raises(ValueError, match='align'):
        ensemble_predictions(frame.assign(ticker=['A', 'B']))


def gate_forecasts(name, mu):
    dates = pd.bdate_range('2020-01-02', periods=20)
    return pd.DataFrame(dict(model=name, date=dates, ticker='A', fold=2020, y_ret_5=0., y_rv_5=1.,
                              label_end_5=dates + pd.Timedelta(days=8), mu=mu, sigma=1., nu=6., rv=1.))


def test_candidate_better_than_adapted_head_but_worse_than_original_tft_cannot_pass():
    frame = pd.concat([gate_forecasts('finbert', .2), gate_forecasts('no_news', 1.), gate_forecasts('raw_tft', 0.)])
    controls = pd.concat([gate_forecasts(name, 1.) for name in ['tft_stocks', 'tft_time', 'tft_counts_only']])
    verdict = news_gate(frame, dict(bootstrap_block=5, bootstrap_samples=50), controls)
    assert verdict['primary_contrast_passed']
    assert verdict['matched_controls_passed']
    assert not verdict['raw_tft_comparison_passed']
    assert not verdict['passed']


def test_overall_gate_stays_pending_until_current_matched_controls_are_supplied():
    frame = pd.concat([gate_forecasts('finbert', 0.), gate_forecasts('no_news', 1.), gate_forecasts('raw_tft', .2)])
    cfg = dict(bootstrap_block=5, bootstrap_samples=50)
    before = news_gate(frame, cfg)
    assert before['primary_contrast_passed'] and before['raw_tft_comparison_passed']
    assert before['matched_controls_status'] == 'pending' and not before['passed']
    controls = pd.concat([gate_forecasts(name, 1.) for name in ['tft_stocks', 'tft_time', 'tft_counts_only']])
    assert news_gate(frame, cfg, controls)['passed']


@pytest.mark.parametrize('consumer', ['run_news', 'run_news_controls'])
@pytest.mark.parametrize('changed', ['configs/news.yaml', 'event_annotations', 'raw_development_news'])
def test_experiment_consumers_reject_stale_features(tmp_path, monkeypatch, consumer, changed):
    import build_news_features as builder
    module = importlib.import_module(consumer)
    state = {'configs/news.yaml': 'config', 'event_annotations': 'labels', 'raw_development_news': 'raw'}
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    monkeypatch.setattr(builder, 'PROCESSED', tmp_path)
    monkeypatch.setattr(builder, 'feature_fingerprint', lambda: dict(state))
    outputs = {}
    for name in ['news_scored.parquet', 'news_features.parquet']:
        pd.DataFrame({'value': [1.]}).to_parquet(tmp_path / name, index=False)
        outputs[name] = builder.file_hash(tmp_path / name)
    destination = tmp_path / 'reports/news/feature_manifest.json'
    destination.parent.mkdir(parents=True)
    destination.write_text(json.dumps(dict(input_fingerprint=state, output_fingerprint=outputs)))
    module.validate_feature_provenance()
    state[changed] = 'changed'
    with pytest.raises(ValueError, match='build_news_features.py'):
        module.validate_feature_provenance()


def test_feature_fingerprint_observes_scoped_input_changes_but_not_later_news(tmp_path, monkeypatch):
    import build_news_features as builder
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    names = ['configs/news.yaml', 'configs/splits.yaml', 'configs/universe.yaml', 'src/aegis/data.py',
             'src/aegis/news.py', 'scripts/build_news_features.py', 'data/models/finbert/revision.txt']
    for name in names:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('input')
    (tmp_path / 'configs/news.yaml').write_text('finbert:\n  model: ProsusAI/finbert\n  revision: r\n  max_length: 128\n  embedding_dimensions: 32\n')
    (tmp_path / 'data/models/finbert/pytorch_model.bin').write_bytes(b'weights')
    raw = pd.DataFrame(dict(news_id=['past', 'future'], headline=['old', 'later'],
                           eligible_session=pd.to_datetime(['2020-01-03', '2023-01-03'])))
    monkeypatch.setattr(builder, 'load_news', lambda columns: raw[raw.eligible_session < pd.Timestamp('2023-01-01')])
    monkeypatch.setattr(builder, 'load_prices', lambda: pd.DataFrame({'date': pd.to_datetime(['2020-01-03'])}))
    original = builder.feature_fingerprint()
    raw.loc[1, 'headline'] = 'different future headline'
    assert builder.feature_fingerprint() == original
    raw.loc[0, 'headline'] = 'changed past headline'
    assert builder.feature_fingerprint() != original


def test_inference_identity_changes_with_weights_tokenizer_or_embedding_settings(tmp_path, monkeypatch):
    import build_news_features as builder
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    model_dir = tmp_path / 'data/models/finbert'
    model_dir.mkdir(parents=True)
    (tmp_path / 'src/aegis').mkdir(parents=True)
    (tmp_path / 'src/aegis/news.py').write_text('feature code')
    weights = model_dir / 'pytorch_model.bin'
    weights.write_bytes(b'original weights')
    cfg = dict(model='ProsusAI/finbert', revision='fixed', max_length=128, embedding_dimensions=32)
    before = builder.inference_fingerprint(cfg)
    assert builder.inference_fingerprint(cfg | {'max_length': 64}) != before
    assert builder.inference_fingerprint(cfg | {'embedding_dimensions': 16}) != before
    weights.write_bytes(b'different weights under the same revision marker')
    assert builder.inference_fingerprint(cfg) != before
    weights.write_bytes(b'original weights')
    (model_dir / 'tokenizer.json').write_text('new tokenizer')
    assert builder.inference_fingerprint(cfg) != before


@pytest.mark.parametrize('change_output', [False, True])
def test_controls_reject_stale_main_predictions(tmp_path, monkeypatch, change_output):
    import run_news
    state = {'config': 'before'}
    monkeypatch.setattr(run_news, 'LOCAL', tmp_path)
    monkeypatch.setattr(run_news, 'PROCESSED', tmp_path)
    monkeypatch.setattr(run_news, 'prediction_fingerprint', lambda: dict(state))
    output = tmp_path / 'news_oos.parquet'
    output.write_bytes(b'forecasts before')
    (tmp_path / 'prediction_manifest.json').write_text(json.dumps(dict(inputs=state, predictions=run_news.file_hash(output))))
    run_news.validate_prediction_provenance()
    if change_output:
        output.write_bytes(b'changed forecasts')
    else:
        state['config'] = 'after'
    with pytest.raises(ValueError, match='--run'):
        run_news.validate_prediction_provenance()
