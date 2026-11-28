import json
import sys

import pytest

import build_fnspid_subset as builder
import verify_inputs


def setup_inputs(tmp_path, monkeypatch):
    out = tmp_path / 'interim'
    out.mkdir()
    raw = tmp_path / 'raw'
    raw.mkdir()
    news, prices = raw / 'news.csv', raw / 'prices.zip'
    news.write_bytes(b'fixed-news')
    prices.write_bytes(b'fixed-prices')
    cfg = {'universe': {'sector': ['AAA']}}
    previous = dict(universe=cfg, sources={p.relative_to(tmp_path).as_posix():
        {'bytes': p.stat().st_size, 'sha256': builder.sha256(p)} for p in [news, prices]},
        news={'nasdaq': {'kept_rows': 123}}, prices={'missing': [], 'rows': 9})
    (out / 'build_manifest.json').write_text(json.dumps(previous))
    (out / 'news_raw.parquet').write_bytes(b'unchanged-output')
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    monkeypatch.setattr(builder, 'OUT', out)
    monkeypatch.setattr(builder, 'NEWS_FILES', {'nasdaq': news})
    monkeypatch.setattr(builder, 'PRICE_ZIP', prices)
    monkeypatch.setattr(builder, 'load_universe', lambda: (cfg, {}, {}))
    monkeypatch.setattr(builder, 'build_prices', lambda _, manifest: manifest['prices'].update(rows=20))
    monkeypatch.setattr(sys, 'argv', ['build', '--only', 'prices'])
    return out, news, previous


def test_partial_build_preserves_untouched_artifact_provenance(tmp_path, monkeypatch):
    out, news, previous = setup_inputs(tmp_path, monkeypatch)
    builder.main()
    result = json.loads((out / 'build_manifest.json').read_text())
    assert result['news'] == previous['news']
    assert result['prices']['rows'] == 20
    assert (out / 'news_raw.parquet').read_bytes() == b'unchanged-output'


def test_partial_build_rejects_changed_raw_inputs_before_overwriting_manifest(tmp_path, monkeypatch):
    out, news, previous = setup_inputs(tmp_path, monkeypatch)
    news.write_bytes(b'changed-news')
    with pytest.raises(ValueError, match='Raw source changed'):
        builder.main()
    assert json.loads((out / 'build_manifest.json').read_text()) == previous


def test_raw_verification_needs_no_private_legacy_or_current_manifest(tmp_path, monkeypatch):
    raw = tmp_path / 'raw'
    raw.mkdir()
    files = [raw / 'news.csv', raw / 'prices.zip']
    for i, path in enumerate(files):
        path.write_bytes(f'original-{i}'.encode())
    evidence = tmp_path / 'reports/reproducibility'
    evidence.mkdir(parents=True)
    reference = {p.relative_to(tmp_path).as_posix(): {'bytes': p.stat().st_size, 'sha256': builder.sha256(p)} for p in files}
    (evidence / 'source_hashes.json').write_text(json.dumps(reference))
    monkeypatch.setattr(verify_inputs, 'ROOT', tmp_path)
    monkeypatch.setattr(verify_inputs, 'OUT', tmp_path / 'no_private_manifest')
    monkeypatch.setattr(verify_inputs, 'NEWS_FILES', {'nasdaq': files[0]})
    monkeypatch.setattr(verify_inputs, 'PRICE_ZIP', files[1])
    verify_inputs.main()
    assert json.loads((evidence / 'source_hashes.json').read_text()) == reference
