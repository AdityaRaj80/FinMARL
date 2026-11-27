"""Cache frozen FinBERT probabilities and projected CLS vectors for development headlines.

python scripts/build_news_features.py [--limit 256] [--batch-size 128]
Full cache and text remain under ignored data/. --limit is smoke-only and cannot write final features.
"""

import argparse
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/news.yaml").read_text())["finbert"]
    revision = cfg["revision"]
    model_dir = ROOT / "data/models/finbert"
    if (model_dir / "revision.txt").read_text().strip() != revision:
        raise ValueError("Local FinBERT revision does not match the frozen configuration")
    columns = ["news_id", "article_id", "source", "ticker", "published_utc", "updated_utc", "eligible_session",
               "eligible_at_utc", "headline", "is_canonical", "hindsight_title", "relevance"]
    raw = load_news(columns=columns)
    articles = eligible_headlines(raw, dev_end())
    articles["text_hash"] = articles.headline.map(lambda s: text_hash(s, revision, cfg["max_length"]))
    annotations = ROOT / "reports/news/event_annotations.csv"
    if annotations.exists():
        labels = pd.read_csv(annotations).drop_duplicates("text_hash").set_index("text_hash").reviewed_event
        articles["event"] = articles.text_hash.map(labels).fillna(articles.event)
    unique = articles.drop_duplicates("text_hash")[["text_hash", "headline"]]
    if args.limit:
        unique = unique.head(args.limit)
    cache_dir = ROOT / "data/interim/finbert" / revision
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
    if len(articles) != len(eligible_headlines(raw, dev_end())):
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
        last_session=str(features.date.max().date()), text="headlines only; late edits and hindsight excluded",
        frozen_test_read=False, projection_seed=0), indent=2))
    print(f"Saved {len(features):,} session rows", flush=True)


if __name__ == "__main__":
    main()
