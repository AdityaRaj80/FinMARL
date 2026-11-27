"""Predeclared frozen-TFT news fusion, impact head and matched negative controls.

python scripts/run_news.py --prepare-stop   # reuse frozen checkpoints; no retraining
python scripts/run_news.py --run            # needs build_news_features.py first
Outputs raw predictions locally and aggregate-only tables under reports/news/.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aegis.data import PROCESSED, check_dev_cutoff, dev_end, load_prices, load_riskfree, splits, universe
from aegis.metrics import block_bootstrap_ci, daily_ic, ic_tstat, oos_r2, qlike
from aegis.models import HAR, equal_weight_targets
from aegis.news import session_features, shuffle_features
from aegis.news_models import FusionHead, ImpactHead
from aegis.sequences import fold_indices
from aegis.train import ensemble, predict
from run_baselines import LGBM, build_panel as baseline_panel, fit_log_variance, MAX_TURNOVER, stats
from run_forecasters import build_model, build_panel, config, load_runs, forecast_frame, strategies
from aegis.backtest import annual_sharpe, simulate

LOCAL = ROOT / "data/interim/news"
OUT = ROOT / "reports/news"
PRICE = ["ret_5", "vol_21", "beta", "spy_vol_21"]


def prepare_stop():
    """Predict the early-stopping slice, which was excluded from encoder weight fitting."""
    torch.set_num_threads(4)
    import aegis.train as training
    training.EVAL_BATCH = 128  # CPU inference must not materialise 4096 full TFT windows at once.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    LOCAL.mkdir(parents=True, exist_ok=True)
    panel, features = build_panel()
    cfg = config()
    for fold in splits()["folds"]:
        year = pd.Timestamp(fold["val"][0]).year
        destination = LOCAL / f"stop_{year}.parquet"
        metadata = destination.with_suffix(".json")
        idx = fold_indices(panel, fold, cfg["shared"]["early_stop_sessions"])
        panel.fit_scaler(panel.dates[idx.fit_d.max()])
        best, _ = load_runs(panel, "tft", year, cfg["shared"], cfg["models"]["tft"])
        inputs = [ROOT / "configs/forecasters.yaml", ROOT / "configs/splits.yaml", ROOT / "configs/universe.yaml",
                  PROCESSED / "prices.parquet", ROOT / "src/aegis/sequences.py", ROOT / "src/aegis/deep.py",
                  ROOT / "src/aegis/features.py", ROOT / "src/aegis/train.py", ROOT / "scripts/run_news.py",
                  *[ROOT / "data/models" / f"tft_{year}_c{best}_s{seed}.pt" for seed in cfg["shared"]["seeds"]]]
        fingerprint = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        if destination.exists() and metadata.exists() and json.loads(metadata.read_text()) == fingerprint:
            continue
        runs = []
        for seed in cfg["shared"]["seeds"]:
            model = build_model("tft", cfg["models"]["tft"][best], panel, len(features))
            checkpoint = ROOT / "data/models" / f"tft_{year}_c{best}_s{seed}.pt"
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.to(device)
            out = predict(model, panel, idx.stop_d, idx.stop_s, device)
            runs.append(dict(d=idx.stop_d, s=idx.stop_s, mu=out.mu, sigma=out.sigma, nu=out.nu, rv=out.rv))
        frame = forecast_frame(panel, runs, year, "tft")
        frame["fit_last_date"] = panel.dates[idx.fit_d.max()]
        frame["stop_first_date"] = panel.dates[idx.stop_d.min()]
        frame.to_parquet(destination, index=False)
        metadata.write_text(json.dumps(fingerprint, indent=2))
        print(f"Prepared {year}: {len(frame)} early-stopping predictions", flush=True)


def article_impact(articles, panel, fold, stop_first, seed, random_embeddings=False):
    embeddings = [c for c in articles if c.startswith("emb_")]
    a = articles.rename(columns={"eligible_session": "date"}).merge(
        panel[["date", "ticker", "vol_21", "beta", "y_ret_5", "label_end_5", "market_y_5"]],
        on=["date", "ticker"], validate="many_to_one")
    # No future labels are inspected to select prediction articles.
    a["impact_target"] = a.y_ret_5 - a.beta * a.market_y_5
    a = a[np.isfinite(a[["vol_21", "beta"]]).all(axis=1)].copy()
    if random_embeddings:
        # Same text has the same random vector, independent of ticker and date.
        keys = sorted(a.text_hash.unique())
        values = np.random.default_rng(seed).normal(size=(len(keys), len(embeddings))).astype("float32")
        lookup = pd.DataFrame(values, index=keys, columns=embeddings)
        a.loc[:, embeddings] = lookup.loc[a.text_hash].to_numpy()
    start = pd.Timestamp(fold["train"][0])
    train = a[(a.date >= start) & (a.date < stop_first) & (a.label_end_5 < stop_first)].dropna(subset=["impact_target"])
    if train.empty:
        raise ValueError("No purged article observations for impact fitting")
    model = ImpactHead(sorted(panel.ticker.unique()), embeddings).fit(train)
    relevant = a[(a.date >= stop_first) & (a.date <= pd.Timestamp(fold["val"][1]))].copy()
    relevant["impact_mean"] = model.predict(relevant)
    relevant["impact_uncertainty"] = model.uncertainty
    return relevant, dict(fold=pd.Timestamp(fold["val"][0]).year, seed=seed, random_embeddings=random_embeddings,
                         training_articles=len(train), last_training_label=str(train.label_end_5.max().date()),
                         first_fusion_date=str(stop_first.date()))


def aggregate_impact(articles):
    group = articles.groupby(["date", "ticker"])
    return group[["impact_mean", "impact_uncertainty"]].mean().add_prefix("news_").reset_index()


def loss_daily(g):
    ratio = g.y_rv_5.clip(lower=1e-8) / g.rv
    nll = -sps.t.logpdf(g.y_ret_5, df=g.nu, loc=g.mu, scale=g.sigma)
    return pd.Series(nll + ratio - np.log(ratio) - 1, index=g.index).groupby(g.date).mean()


def score(g, model, fold):
    ic = daily_ic(g, "mu", "y_ret_5").dropna()
    half = sps.t.ppf(0.95, g.nu) * g.sigma
    return dict(model=model, fold=fold, rows=len(g), nll=-sps.t.logpdf(g.y_ret_5, df=g.nu, loc=g.mu, scale=g.sigma).mean(),
                qlike=qlike(g.y_rv_5.clip(lower=1e-8), g.rv), primary=loss_daily(g).mean(),
                coverage_90=(np.abs(g.y_ret_5 - g.mu) <= half).mean(), ic=ic.mean(), ic_t=ic_tstat(ic),
                r2=oos_r2(g.y_ret_5, g.mu))


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/news.yaml").read_text())["experiment"]
    panel, price_columns, tickers, px, sectors = baseline_panel()
    check_dev_cutoff(panel.date.max())
    # The benchmark's label follows exactly the same next-open convention.
    from aegis.features import make_labels
    market = make_labels(px[px.ticker == "SPY"], horizons=(5,))[["date", "y_ret_5"]].rename(columns={"y_ret_5": "market_y_5"})
    panel = panel.merge(market, on="date", validate="many_to_one")
    news = pd.read_parquet(PROCESSED / "news_features.parquet")
    articles = pd.read_parquet(PROCESSED / "news_scored.parquet")
    check_dev_cutoff(news.date.max())
    check_dev_cutoff(articles.eligible_session.max())
    # Only pre-experiment coverage defines tiers; later coverage cannot change membership.
    initial = news[news.date.between("2016-01-01", pd.Timestamp(cfg["news_tiers_fit_until"]))].groupby("ticker").news_own_missing.mean()
    tiers = pd.Series(np.select([initial < 0.4, initial < 0.7], ["dense", "medium"], "sparse"), index=initial.index)
    pd.DataFrame({"missing_share_2016_2018": initial, "tier": tiers}).to_csv(OUT / "tiers.csv")
    features = [c for c in news if c.startswith("news_")]
    generic = [c for c in features if "emb_" not in c]
    outputs, impact_audit = [], []
    oos = pd.read_parquet(PROCESSED / "forecaster_oos.parquet")
    check_dev_cutoff(oos.date.max())
    for fold in splits()["folds"]:
        year = pd.Timestamp(fold["val"][0]).year
        stop = pd.read_parquet(LOCAL / f"stop_{year}.parquet")
        stop_first = stop.stop_first_date.iloc[0]
        val_start, val_end = map(pd.Timestamp, fold["val"])
        # Freeze matched stop/validation rows before any features or controls are joined.
        past = stop.drop(columns=["fit_last_date", "stop_first_date", "fold"])
        future = oos[oos.fold == year][["date", "ticker", "tft_mu", "tft_sigma", "tft_nu", "tft_rv"]]
        base = pd.concat([past, future], ignore_index=True).merge(panel, on=["date", "ticker"], validate="one_to_one")
        base = base.merge(news, on=["date", "ticker"], validate="one_to_one")
        stop_mask = (base.date < val_start) & (base.label_end_5 < val_start)
        val_mask = base.date >= val_start
        assert base.loc[stop_mask, "label_end_5"].max() < val_start
        raw = base.loc[val_mask, ["date", "ticker", "y_ret_5", "y_rv_5", "label_end_5"]].copy()
        raw = raw.assign(**{k: base.loc[val_mask, f"tft_{k}"].to_numpy() for k in ["mu", "sigma", "nu", "rv"]}, model="raw_tft", seed=-1, fold=year)
        outputs.append(raw)
        for seed in cfg["seeds"]:
            impact_articles, audit = article_impact(articles, panel, fold, stop_first, seed)
            impact_audit.append(audit)
            impact = aggregate_impact(impact_articles)
            real = base.merge(impact, on=["date", "ticker"], how="left", validate="one_to_one").fillna({"news_impact_mean": 0., "news_impact_uncertainty": 0.})
            impact_cols = features + ["news_impact_mean", "news_impact_uncertainty"]
            random_articles, audit = article_impact(articles, panel, fold, stop_first, seed, True)
            impact_audit.append(audit)
            random_sessions = session_features(random_articles.rename(columns={"date": "eligible_session"}),
                pd.DatetimeIndex(sorted(panel.date.unique())), tickers, [c for c in articles if c.startswith("emb_")])
            embedding_features = [c for c in features if "emb_" in c]
            random_frame = base.drop(columns=embedding_features).merge(
                random_sessions[["date", "ticker", *embedding_features]], on=["date", "ticker"], validate="one_to_one")
            random_frame = random_frame.merge(aggregate_impact(random_articles), on=["date", "ticker"], how="left", validate="one_to_one").fillna({"news_impact_mean": 0., "news_impact_uncertainty": 0.})
            for variant in cfg["controls"]:
                data = real
                cols = PRICE if variant == "no_news" else PRICE + (generic if variant == "finbert" else impact_cols)
                if variant in ["shuffled_stocks", "shuffled_time"]:
                    data = shuffle_features(real, impact_cols, "stocks" if variant == "shuffled_stocks" else "time", seed)
                elif variant == "random_embeddings":
                    data = random_frame
                model = FusionHead(cols, cfg["alpha"]).fit(data.loc[stop_mask])
                predictions = model.predict(data.loc[val_mask])
                out = data.loc[val_mask, ["date", "ticker", "y_ret_5", "y_rv_5", "label_end_5"]].copy()
                outputs.append(out.assign(**predictions, model=variant, seed=seed, fold=year))
            print(f"News fusion {year}, seed {seed} complete", flush=True)
        # A simpler news-conditioned ML comparison, fitted on the same full fold as the old baselines.
        joined = panel.merge(news, on=["date", "ticker"], validate="one_to_one")
        train = joined[(joined.date >= pd.Timestamp(fold["train"][0])) & (joined.label_end_5 < val_start)]
        valid = joined[joined.date.between(val_start, val_end)]
        for variant, columns in [("lgbm_price", price_columns), ("lgbm_news", price_columns + generic)]:
            runs = []
            for seed in cfg["seeds"]:
                params = LGBM | dict(random_state=seed, n_jobs=4)
                mean = lgb.LGBMRegressor(**params).fit(train[columns], train.y_ret_5).predict(valid[columns])
                rv = fit_log_variance(lgb.LGBMRegressor(**params), train, valid, columns, "y_rv_5")
                runs.append(dict(mu=mean, rv=rv, sigma=np.sqrt(rv * 4 / 6), nu=np.full(len(rv), 6.)))
            pred = ensemble(runs)
            outputs.append(valid[["date", "ticker", "y_ret_5", "y_rv_5", "label_end_5"]].assign(**pred, model=variant, seed=-1, fold=year))
        har = valid[["date", "ticker", "y_ret_5", "y_rv_5", "label_end_5"]].copy()
        rv = HAR().fit(train, "y_rv_5").predict(valid)
        outputs.append(har.assign(mu=0., rv=rv, sigma=np.sqrt(rv * 4 / 6), nu=6., model="har", seed=-1, fold=year))
    per_seed = pd.concat(outputs, ignore_index=True)
    per_seed.to_parquet(PROCESSED / "news_oos_per_seed.parquet", index=False)
    scored = per_seed[(per_seed.label_end_5 <= pd.to_datetime(per_seed.fold.astype(str) + "-12-31")) & per_seed.y_ret_5.notna()]
    pd.DataFrame([score(g, f"{name}_s{seed}", "all") for (name, seed), g in scored.groupby(["model", "seed"])]).round(6).to_csv(OUT / "per_seed.csv", index=False)
    # The same mean/variance ensemble convention as the original TFT experiment.
    predictions = per_seed.groupby(["model", "date", "ticker", "fold"], as_index=False).agg(
        mu=("mu", "mean"), sigma=("sigma", lambda s: np.sqrt(np.mean(s ** 2))), rv=("rv", "mean"), nu=("nu", "mean"),
        y_ret_5=("y_ret_5", "first"), y_rv_5=("y_rv_5", "first"), label_end_5=("label_end_5", "first"))
    predictions.to_parquet(PROCESSED / "news_oos.parquet", index=False)
    evaluate(predictions, tiers, sectors, px, cfg)
    pd.DataFrame(impact_audit).to_csv(OUT / "impact_fit_audit.csv", index=False)


def evaluate(predictions, tiers, sectors, px, cfg):
    scored = predictions[(predictions.label_end_5 <= pd.to_datetime(predictions.fold.astype(str) + "-12-31")) & predictions.y_ret_5.notna()]
    rows, tier_rows, gaps = [], [], []
    for name, g in scored.groupby("model"):
        rows.append(score(g, name, "all"))
        rows.extend(score(f, name, year) for year, f in g.groupby("fold"))
        for tier, f in g.assign(tier=g.ticker.map(tiers)).groupby("tier"):
            tier_rows.append(score(f, name, tier))
    scores = pd.DataFrame(rows)
    scores.round(6).to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(tier_rows).round(6).to_csv(OUT / "by_tier.csv", index=False)
    daily = {name: loss_daily(g) for name, g in scored.groupby("model")}
    for name in daily:
        reference = "lgbm_price" if name == "lgbm_news" else "no_news"
        if name == reference:
            continue
        gap = daily[name] - daily[reference]
        lo, hi = block_bootstrap_ci(gap, lambda s: s.mean(), block=cfg["bootstrap_block"], n=cfg["bootstrap_samples"])
        gaps.append(dict(model=name, reference=reference, primary_gap=gap.mean(), lo=lo, hi=hi))
    pd.DataFrame(gaps).round(6).to_csv(OUT / "primary_gaps.csv", index=False)
    # Same execution, risk limits and costs as the original baseline evaluation.
    dates = pd.DatetimeIndex(sorted(predictions.date.unique()))
    tickers = sorted(predictions.ticker.unique())
    opens = px[px.ticker.isin(tickers)].pivot(index="date", columns="ticker", values="adj_open").loc[dates, tickers]
    rf = load_riskfree().rf_period
    spy = px[px.ticker == "SPY"].set_index("date").adj_open.loc[dates].pct_change().dropna()
    run_cfg = dict(max_turnover=MAX_TURNOVER, fund_first_trade=True)
    ew = equal_weight_targets(dates, tickers, 21)
    ew_results = {cost: simulate(ew, opens, rf, cost, **run_cfg) for cost in [5, 10]}
    strategy_rows = []
    for name, g in predictions.groupby("model"):
        wide = g.rename(columns={k: f"{name}_{k}" for k in ["mu", "sigma", "nu", "rv"]})
        for strategy, target in strategies(wide, name, sectors, opens, rf).items():
            res = simulate(target, opens, rf, 5, **run_cfg)
            row = stats(res, rf, spy)
            paired = pd.DataFrame({"a": res.returns - rf.reindex(res.returns.index),
                "b": ew_results[5].returns - rf.reindex(ew_results[5].returns.index)}).dropna()
            stat = lambda d: (d.a.mean() / d.a.std() - d.b.mean() / d.b.std()) * np.sqrt(252)
            lo, hi = block_bootstrap_ci(paired, stat, block=20, n=cfg["bootstrap_samples"])
            strategy_rows.append(dict(strategy=strategy, **row, gap_to_ew=stat(paired), lo=lo, hi=hi,
                gap_to_ew_10bps=annual_sharpe(simulate(target, opens, rf, 10, **run_cfg).returns, rf) - annual_sharpe(ew_results[10].returns, rf)))
    pd.DataFrame(strategy_rows).round(6).to_csv(OUT / "strategy_scores.csv", index=False)
    overall = scores[scores.fold == "all"].set_index("model")
    gap = next(g for g in gaps if g["model"] == "finbert")
    passes = gap["hi"] < 0 and overall.loc["finbert", "nll"] <= overall.loc["no_news", "nll"] and overall.loc["finbert", "qlike"] <= overall.loc["no_news", "qlike"]
    (OUT / "gate.json").write_text(json.dumps(dict(primary_candidate="finbert", reference="no_news", passed=bool(passes),
        primary_gap=gap, architecture="frozen TFT plus Ridge late fusion, not end-to-end retraining",
        impact="rule-assisted event taxonomy; needs independent human label validation",
        frozen_test_read=False, default="LightGBM and pooled HAR remain default; this experiment does not promote a trading strategy"), indent=2))
    print(scores[scores.fold == "all"].round(5).to_string(index=False), flush=True)
    print(json.loads((OUT / "gate.json").read_text()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-stop", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.prepare_stop:
        prepare_stop()
    if args.run:
        run()
