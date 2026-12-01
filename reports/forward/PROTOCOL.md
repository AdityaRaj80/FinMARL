# Forward paper trading from 2026-10-29: protocol (fixed and committed before the first forward decision)

Written 2026-11-29. This is the forward shadow period in `configs/splits.yaml`: the only period no model or
rule here has seen. It is **paper trading**: no orders are sent anywhere.

## What runs

The defaults that came out of Steps 1–8, unchanged:

1. **Return forecast:** a 5-seed LightGBM bag (B0 settings). **Variance forecast:** pooled log-HAR.
2. **Retraining:** yearly. The 2026 models are fitted on outcomes whose window ended before 2026-01-01. That's
   the same fit as the 2026 fold of the external run. The 2027 models are refitted on 2027-01-01's matured
   outcomes, and so on.
3. **Decision rule:** the corrected Step 5 rule (`scripts/run_replay.py: decide`):
   - lower bound = mean − 1.645 × spread − risk-free − round-trip cost;
   - the top 8 positive lower bounds at 12.5% each, decided every 5 sessions, counting from the first forward
     session;
   - every positive target is evidence-checked at every decision.
4. **Limits and fail-safes:** the frozen Step 5 set (`aegis.paper`). That includes the stale-news halt, which
   stops buying when the newest article is over 7 days old.

## Data, and when it may be used

- **Prices:** Yahoo daily bars, appended to `data/forward/prices.parquet`.
  - A stored bar is never rewritten.
  - A session's bar counts only from its 17:00 New York decision.
  - Forward stock splits are carried back so they don't look like crashes.
  - **Dividends in the forward period are not credited:** forward returns are price returns. That's a small,
    known downward bias.
- **Risk-free rate:** FRED DTB3, appended to `data/forward/riskfree.parquet` the same way.
- **News:** Alpaca, through `aegis.ingest`, with headlines, summaries and bodies, stored locally.
  - **Go-live** is the first run that reaches the news feed, and it is recorded in `data/forward/state.json`.
  - After go-live, an item is usable only from the later of its publication time and the time we fetched it.
    Late arrivals can't change past decisions.
  - Items fetched by the catch-up run before go-live keep their publication time and are counted as
    *backfilled*.
- **New news provider, not yet audited.** Alpaca moved away from Benzinga in November 2026
  ([DATA_RIGHTS.md](../../docs/DATA_RIGHTS.md)). Forward news goes only into a separate forward index
  (`data/rag/forward_rag.duckdb`, snapshot plus forward news), never into the historical one. Each item records
  its provider. Forward results carry the label "new news provider, not yet audited" until coverage,
  timestamps and licence terms are audited.
- **Filings:** 8-K Item 2.02 exhibits accepted since the snapshot, fetched once each, go into a separate forward
  filing index (`data/rag/forward_filings.duckdb`).

## Ledger and integrity

- **One ledger per pass.** Each daily pass re-simulates the whole forward period through the paper engine into
  a new dated ledger, `data/forward/ledgers/`.
- **Nothing decided can change.** A new ledger must repeat the previous ledger's records exactly; only its
  header and new records may differ. If it doesn't, the pass stops and reports instead of carrying on.
- **Committed code only.** The runner refuses to run on uncommitted code, or without this protocol.

## What is reported

`data/forward/status.json` after every pass:
- the fixed rule's NAV against equal weight under the same limits and costs, with return, Sharpe, drawdown,
  turnover and cost;
- decisions, halts, blocked buys and holdings;
- the news provider mix and the backfilled count;
- whether history was unchanged.

## Rules

- **No changes after looking.** Nothing is tuned on forward results. A change to a default needs a new protocol,
  committed before the change takes effect, and the forward record before it stays as it was.
- **Results need time.** One forward quarter can't separate the rule from equal weight. 2023 showed that a single
  year's Sharpe interval spans about 4 points.
