# Paper-trading replay, 2019–2022 — 2026-11-28

**Regenerated 2026-11-29 with the corrected code.** Aditya's review found that pre-trade validation skipped names whose desired weight was unchanged since the last decision, so a buy blocked once could go through later unchecked, and that an empty retrieval passed as evidence ([PR fixes](pr_fixes.md)). Every positive target is now checked at every decision. The figures below are the corrected run. The superseded run had 683 checks, 34 blocked buys and a Sharpe of 0.297; it is kept, unused, in `data/legacy_2026-11-28_before_pr_fixes/`. The conclusion is unchanged.

Status Step 5. This is a full historical replay of the development folds through the paper-trading engine:
news, then forecast, then evidence check, signal, hard limits and fail-safes, then the paper trade and the
decision ledger. Nothing from 2023 onward is read. **This replay tests the machinery. It doesn't promote a
strategy:** the signal here loses to equal weight under the same limits.

The universe caveat from the [jury review](jury_review.md) applies here too: the 25 names are a
retrospectively selected legacy cohort, so these returns are conditional on that cohort.

## What runs

| Part | As built |
|---|---|
| Forecast | For each fold, 5 LightGBM return models (the B0 settings, seeds 0–4), fitted on that fold's training years with the usual purge. Each fold's model hash is logged |
| Signal | Lower bound = bag mean − 1.645 × bag spread − risk-free − round-trip cost, over the 5-session label. Hold up to 8 names with a positive bound, 12.5% each, decided every 5 sessions. The zero threshold and the 1.645 are fixed in advance, not tuned |
| News | The Step 3 news model failed its gate, so news enters only as evidence. Before any buy, a point-in-time RAG company query is run for that name at 17:00 New York time on the decision day |
| Limits (`aegis.paper.LIMITS`, frozen) | Long or flat, at most 15% per name, 40% per sector and 100% gross, turnover at most 20% of NAV per session (the first funding trade included), and a cost floor of 5 bps per side |
| Fail-safes | Buying stops, while selling continues, when: the risk-free rate is missing; the news snapshot is over 7 days old; the model is missing; a name's feature row or forecast is missing; its evidence fails, contains instruction-like text or is contradicted by the SEC filing; or a proposed target breaks a limit. Every reason is logged |
| Ledger | A hash-chained JSONL file, written once in event order: `run` header (commit, data and config hashes, RAG corpus version, model hashes, parameters), `decision`, `fill`, `outcome`. Outcomes are separate records that point back to their decision, so no record is ever rewritten |

## Results

| | Replay | Equal weight, same limits | Cash |
|---|---:|---:|---:|
| Annual return | 5.5% | 12.6% | 1.1% |
| Annual volatility | 25.6% | 22.3% | — |
| Sharpe | 0.29 | 0.59 | — |
| Max drawdown | −47.2% | −35.0% | — |
| Turnover per year | 37.8× | 0.9× | — |
| Cost per year | 1.89% | 0.05% | — |
| Average invested | 68.0% | 99.7% | 0% |

| Year | Replay | Equal weight |
|---|---:|---:|
| 2019 | 15.0% | 23.6% |
| 2020 | 1.8% | 13.5% |
| 2021 | 21.3% | 33.1% |
| 2022 | −12.7% | −14.0% |

- 202 decisions and 1,148 evidence checks. On average, 12.5 of 25 names had a positive lower bound.
- **Fail-safes:** 46 buys were blocked because the evidence was contradicted by the SEC filing. No halts fired:
  data, news and models were present on every decision day.
- **Ledger:** 1,210 records (1 run, 202 decisions, 806 fills, 201 outcomes), and the chain is valid.
- **Determinism:** two corrected runs from commit `09614a2` (merged main), each into its own file,
  produced byte-identical ledgers (sha256 `332258c9…68ec55e00`) and identical summaries. The second run read retrieval results from the cache; RAG's own tests cover fresh
  results across processes.

The weekly top-8 rotation trades too much: 38× turnover a year costs 1.9% a year at 5 bps. A real strategy
needs a turnover penalty or holding bands. That belongs in Step 6, where MAPPO must beat cost-matched
alternatives.

## Reproduce

```
python scripts/run_replay.py                    # writes data/paper/replay.jsonl (refuses to overwrite)
python scripts/run_replay.py --ledger data/paper/replay_run2.jsonl --rag-ledger data/paper/replay_retrieval_run2.jsonl
```

The first run takes about 25 minutes, mostly the evidence queries. Repeats take about 40 s from the RAG cache.
Outputs: [summary.json](replay/summary.json) and [by_year.csv](replay/by_year.csv). The ledgers are local and
gitignored. A run's ledger header records the commit it ran from.
