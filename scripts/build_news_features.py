"""Cache frozen FinBERT probabilities and projected CLS vectors for development headlines.

python scripts/build_news_features.py [--limit 256] [--batch-size 128]
Full cache and text remain under ignored data/. --limit is smoke-only and cannot write final features.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aegis.data import PROCESSED, dev_end, load_news, load_prices, universe
from aegis.news import eligible_headlines, session_features, text_hash

FEATURE_COLUMNS = ["news_id", "article_id", "source", "ticker", "published_utc", "updated_utc", "eligible_session",
                   "eligible_at_utc", "headline", "is_canonical", "hindsight_title", "relevance"]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def inference_fingerprint(cfg):
    model_dir = ROOT / 'data/models/finbert'
    names = ['config.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt', 'tokenizer.json', 'added_tokens.json',
             'model.safetensors', 'pytorch_model.bin', 'revision.txt']
    if not any((model_dir / name).exists() for name in ['model.safetensors', 'pytorch_model.bin']):
        raise ValueError('Missing FinBERT weights; run scripts/download_finbert.py')
    return dict(config=cfg, builder=file_hash(Path(__file__)), features=file_hash(ROOT / 'src/aegis/news.py'),
                model_files={name: file_hash(model_dir / name) if (model_dir / name).exists() else None for name in names})


def feature_fingerprint(raw=None):
    """Fingerprint model inputs without admitting raw news after development."""
    raw = load_news(columns=FEATURE_COLUMNS) if raw is None else raw
    raw = raw.sort_values('news_id').reset_index(drop=True)
    dates = pd.DatetimeIndex(sorted(load_prices().date.unique()))
    inputs = ["configs/news.yaml", "configs/splits.yaml", "configs/universe.yaml", "src/aegis/data.py",
              "src/aegis/news.py", "scripts/build_news_features.py", "data/models/finbert/revision.txt"]
    values = {name: file_hash(ROOT / name) for name in inputs}
    annotations = ROOT / "reports/news/event_annotations.csv"
    values["event_annotations"] = file_hash(annotations) if annotations.exists() else None
    values["raw_development_news"] = hashlib.sha256(pd.util.hash_pandas_object(raw, index=False).to_numpy().tobytes()).hexdigest()
    values["development_calendar"] = hashlib.sha256(dates.asi8.tobytes()).hexdigest()
    cfg = yaml.safe_load((ROOT / 'configs/news.yaml').read_text())['finbert']
    values['inference'] = inference_fingerprint(cfg)
    return values


def validate_feature_provenance():
    message = "Missing or stale news features; run scripts/build_news_features.py"
    try:
        manifest = json.loads((ROOT / "reports/news/feature_manifest.json").read_text())
        if manifest.get("input_fingerprint") != feature_fingerprint():
            raise ValueError(message)
        outputs = {name: file_hash(PROCESSED / name) for name in ["news_scored.parquet", "news_features.parquet"]}
        if manifest.get("output_fingerprint") != outputs:
            raise ValueError(message)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(message) from error
    return manifest


def headline_options(cfg):
    """Unsupported architecture choices fail instead of silently running another design."""
    if cfg["model"] != "ProsusAI/finbert" or cfg["text"] != "headline_only":
        raise ValueError("This feature builder supports ProsusAI/finbert with headline_only text")
    for key in ["exclude_hindsight_primary", "exclude_updates_after_decision"]:
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be a boolean")
    return dict(strict=cfg["exclude_hindsight_primary"], source=cfg["source"],
                exclude_updates_after_decision=cfg["exclude_updates_after_decision"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/news.yaml").read_text())["finbert"]
    options = headline_options(cfg)
    revision = cfg["revision"]
    model_dir = ROOT / "data/models/finbert"
    if (model_dir / "revision.txt").read_text().strip() != revision:
        raise ValueError("Local FinBERT revision does not match the frozen configuration")
    raw = load_news(columns=FEATURE_COLUMNS)
    fingerprint = feature_fingerprint(raw)
    articles = eligible_headlines(raw, dev_end(), **options)
    eligible_rows = len(articles)
    articles["text_hash"] = articles.headline.map(lambda s: text_hash(s, revision, cfg["max_length"]))
    annotations = ROOT / "reports/news/event_annotations.csv"
    if annotations.exists():
        labels = pd.read_csv(annotations).drop_duplicates("text_hash").set_index("text_hash").reviewed_event
        articles["event"] = articles.text_hash.map(labels).fillna(articles.event)
    unique = articles.drop_duplicates("text_hash")[["text_hash", "headline"]]
    if args.limit:
        unique = unique.head(args.limit)
    # Cache inference code/config provenance too; a rebuilt feature table must not
    # relabel vectors produced by different inference settings as current output.
    inference_key = hashlib.sha256(json.dumps(inference_fingerprint(cfg), sort_keys=True).encode()).hexdigest()[:16]
    cache_dir = ROOT / "data/interim/finbert" / revision / inference_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(cache_dir.glob("part_*.parquet"))
    done = set()
    for f in existing:
        done.update(pd.read_parquet(f, columns=["text_hash"]).text_hash)
    pending = unique[~unique.text_hash.isin(done)]
    print(f"Eligible rows {len(articles):,}; unique texts {len(unique):,}; pending {len(pending):,}", flush=True)
    if len(pending):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(device).eval()
        labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
        projection = torch.from_numpy(np.random.default_rng(0).normal(0, 1 / np.sqrt(model.config.hidden_size),
                                       (model.config.hidden_size, cfg["embedding_dimensions"])).astype("float32")).to(device)
        batch_size = args.batch_size or cfg["batch_size"]
        start = time.monotonic()
        for offset in range(0, len(pending), 4096):
            shard = pending.iloc[offset:offset + 4096]
            outputs = []
            for i in range(0, len(shard), batch_size):
                part = shard.iloc[i:i + batch_size]
                tokens = tokenizer(part.headline.tolist(), padding=True, truncation=True,
                                   max_length=cfg["max_length"], return_tensors="pt").to(device)
                with torch.inference_mode():
                    encoded = model.bert(**tokens, return_dict=True)
                    logits = model.classifier(model.dropout(encoded.pooler_output))
                    probs = logits.softmax(-1).float().cpu().numpy()
                    emb = (encoded.last_hidden_state[:, 0].float() @ projection).cpu().numpy()
                out = pd.DataFrame({"text_hash": part.text_hash.to_numpy(), **{
                    f"p_{short}": probs[:, labels[name]] for short, name in [("pos", "positive"), ("neg", "negative"), ("neu", "neutral")]}})
                for j in range(emb.shape[1]):
                    out[f"emb_{j}"] = emb[:, j]
                outputs.append(out)
            shard_path = cache_dir / f"part_{len(existing) + offset // 4096:05d}.parquet"
            temporary = shard_path.with_suffix(".tmp")
            pd.concat(outputs, ignore_index=True).to_parquet(temporary, index=False)
            temporary.replace(shard_path)
            print(f"Scored {min(offset + 4096, len(pending)):,}/{len(pending):,} in {time.monotonic() - start:.0f}s", flush=True)
    if args.limit:
        print("Smoke complete; final feature table not written", flush=True)
        return
    cache = pd.concat([pd.read_parquet(f) for f in sorted(cache_dir.glob("part_*.parquet"))], ignore_index=True)
    if cache.text_hash.duplicated().any():
        raise ValueError("Duplicate cache keys")
    articles = articles.merge(cache, on="text_hash", validate="many_to_one")
    if len(articles) != eligible_rows:
        raise ValueError("Incomplete sentiment cache")
    # Store article-level fields for the impact head. Text stays local only.
    articles.to_parquet(PROCESSED / "news_scored.parquet", index=False)
    prices = load_prices()
    sessions = pd.DatetimeIndex(sorted(prices.date.unique()))
    tickers = [t for names in universe()["universe"].values() for t in names]
    features = session_features(articles, sessions, tickers, [f"emb_{i}" for i in range(cfg["embedding_dimensions"])])
    features.to_parquet(PROCESSED / "news_features.parquet", index=False)
    out = ROOT / "reports/news"
    out.mkdir(parents=True, exist_ok=True)
    (out / "feature_manifest.json").write_text(json.dumps(dict(model=cfg["model"], revision=revision, max_length=cfg["max_length"],
        input_rows=len(raw), eligible_rows=len(articles), unique_texts=len(unique), session_rows=len(features),
        last_session=str(features.date.max().date()), text="headlines only", source=cfg["source"],
        exclude_updates_after_decision=cfg["exclude_updates_after_decision"], exclude_hindsight=cfg["exclude_hindsight_primary"],
        frozen_test_read=False, projection_seed=0, input_fingerprint=fingerprint,
        output_fingerprint={name: file_hash(PROCESSED / name) for name in ["news_scored.parquet", "news_features.parquet"]}), indent=2))
    print(f"Saved {len(features):,} session rows", flush=True)


if __name__ == "__main__":
    main()
