"""Matched generic-news controls and LightGBM attribution checks. No retuning.

Complements the impact-head controls in run_news.py. The LightGBM checks are
secondary diagnostics, added after the initial primary TFT news test failed.
"""

import sys
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aegis.data import PROCESSED, check_dev_cutoff, splits
from aegis.metrics import block_bootstrap_ci
from aegis.news import shuffle_features
from aegis.news_models import FusionHead
from aegis.train import ensemble
from run_baselines import LGBM, build_panel, fit_log_variance
from run_news import OUT, PRICE, load_stop, loss_daily, news_gate, score, validate_prediction_provenance
from build_news_features import validate_feature_provenance


def main():
    validate_feature_provenance()
    validate_prediction_provenance()
    cfg = yaml.safe_load((ROOT / "configs/news.yaml").read_text())["experiment"]
    panel, columns, tickers, px, sector = build_panel()
    news = pd.read_parquet(PROCESSED / "news_features.parquet")
    check_dev_cutoff(news.date.max())
    generic = [c for c in news if c.startswith("news_") and "emb_" not in c]
    counts = [c for c in generic if not any(s in c for s in ["sentiment", "positive", "negative", "conflict"])]
    oos = pd.read_parquet(PROCESSED / "forecaster_oos.parquet")
    real = pd.read_parquet(PROCESSED / "news_oos.parquet")
    check_dev_cutoff(oos.date.max())
    check_dev_cutoff(real.date.max())
    joined = panel.merge(news, on=["date", "ticker"], validate="one_to_one")
    out = []
    for fold in splits()["folds"]:
        year = pd.Timestamp(fold["val"][0]).year
        val_start, val_end = map(pd.Timestamp, fold["val"])
        stop = load_stop(year).drop(columns=["fit_last_date", "stop_first_date", "fold"])
        forecast = oos[oos.fold == year][["date", "ticker", "tft_mu", "tft_sigma", "tft_nu", "tft_rv"]]
        fusion = pd.concat([stop, forecast], ignore_index=True).merge(joined, on=["date", "ticker"], validate="one_to_one")
        stop_mask = (fusion.date < val_start) & (fusion.label_end_5 < val_start)
        val_mask = fusion.date >= val_start
        for variant in ["stocks", "time", "counts_only"]:
            tree_runs = []
            fusion_runs = []
            for seed in cfg["seeds"]:
                tree = joined if variant == "counts_only" else shuffle_features(joined, generic, variant, seed)
                fused = fusion if variant == "counts_only" else shuffle_features(fusion, generic, variant, seed)
                active = counts if variant == "counts_only" else generic
                train = tree[(tree.date >= pd.Timestamp(fold["train"][0])) & (tree.label_end_5 < val_start)]
                valid = tree[tree.date.between(val_start, val_end)]
                model = FusionHead(PRICE + active, cfg["alpha"]).fit(fused.loc[stop_mask])
                fusion_runs.append(model.predict(fused.loc[val_mask]))
                params = LGBM | dict(random_state=seed, n_jobs=4)
                mu = lgb.LGBMRegressor(**params).fit(train[columns + active], train.y_ret_5).predict(valid[columns + active])
                rv = fit_log_variance(lgb.LGBMRegressor(**params), train, valid, columns + active, "y_rv_5")
                tree_runs.append(dict(mu=mu, rv=rv, sigma=np.sqrt(rv * 4 / 6), nu=np.full(len(rv), 6.)))
            for name, rows, runs in [(f"tft_{variant}", fused.loc[val_mask], fusion_runs), (f"lgbm_{variant}", valid, tree_runs)]:
                frame = rows[["date", "ticker", "y_ret_5", "y_rv_5", "label_end_5"]].assign(**ensemble(runs), model=name, fold=year)
                out.append(frame)
            print(f"Matched control {year} {variant} complete", flush=True)
    controls = pd.concat(out, ignore_index=True)
    controls.to_parquet(PROCESSED / "news_controls_oos.parquet", index=False)
    controls = controls[(controls.label_end_5 <= pd.to_datetime(controls.fold.astype(str) + "-12-31")) & controls.y_ret_5.notna()]
    real = real[(real.label_end_5 <= pd.to_datetime(real.fold.astype(str) + "-12-31")) & real.y_ret_5.notna()]
    scores = [score(g, name, year) for (name, year), g in controls.groupby(["model", "fold"])]
    scores += [score(g, name, "all") for name, g in controls.groupby("model")]
    pd.DataFrame(scores).round(6).to_csv(OUT / "matched_control_scores.csv", index=False)
    gaps = []
    for name, g in controls.groupby("model"):
        candidate = "finbert" if name.startswith("tft_") else "lgbm_news"
        gap = loss_daily(real[real.model == candidate]) - loss_daily(g)
        lo, hi = block_bootstrap_ci(gap, lambda x: x.mean(), block=cfg["bootstrap_block"], n=cfg["bootstrap_samples"])
        gaps.append(dict(candidate=candidate, reference=name, primary_gap=gap.mean(), lo=lo, hi=hi))
    pd.DataFrame(gaps).round(6).to_csv(OUT / "matched_control_gaps.csv", index=False)
    # Finalize from the current in-memory forecasts, never an earlier gate/table.
    (OUT / 'gate.json').write_text(json.dumps(news_gate(real, cfg, controls), indent=2))
    print(pd.DataFrame(gaps).round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
