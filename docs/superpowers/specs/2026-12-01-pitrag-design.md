# pitrag: a reusable, live, point-in-time evidence engine for stock news

**Date:** 2026-12-01 · **Status:** design; owner decisions recorded, awaiting approval · **Branch:** `docs/pitrag-design`

## 1. Why

AEGIS's retrieval layer (`src/aegis/retrieval/`, `src/aegis/ingest.py`, about 800 lines) is the strongest
reusable part of the project:
- point-in-time search that cannot return the future;
- hybrid keyword and embedding search;
- SEC filing checks of reported figures;
- a hash-chained audit ledger, a citation validator and prompt-injection flags.

Today it only works inside AEGIS, only on a frozen historical index, and only for 25 hardcoded stocks.

The owner wants it to:
1. **Run on live data:** news and filings arrive during the day and are searchable well before the daily
   decision.
2. **Work for any stock list** chosen in configuration, not hand-written aliases.
3. **Be reusable in other projects**, including later work at a bank, as an installable package and a local
   service.
4. **Feed forecasting:** daily, point-in-time news features per stock (counts, bursts, filing events) for
   volatility, risk and Sharpe models. MARL agents then sit on top and decide what evidence to fetch, when to
   refresh a forecast and how much to hold.

**Agreed scope (2026-12-01):**
- one decision a day at 17:00 New York;
- US-listed stocks, up to a few hundred names;
- live running on CPU only, with the GPU used only for bulk backfills;
- validation by backtest first, then a forward paper test.

## 2. Goals, non-goals, anti-goals

**Goals**
- G1. An installable package, `pitrag`, with no dependency on `aegis`. AEGIS becomes one of its users.
- G2. Incremental indexing. A new article or filing becomes searchable without a rebuild.
- G3. Point-in-time results that survive live updates: a call for cutoff T returns identical results before
  and after any later ingest.
- G4. Any stock list from configuration. Company names, CIKs and sectors are resolved automatically from SEC
  data, with optional manual overrides.
- G5. Pluggable sources:
  - Alpaca news, REST, with bodies;
  - SEC EDGAR filings, including the 8-K Item 2.02 exhibit text;
  - at least one free press-release RSS wire.
- G6. A small local HTTP service and a CLI, so non-Python projects can use it.
- G7. Daily point-in-time news features per ticker, exported for forecasting models.
- G8. Operational visibility: per-source lag, last success and error, and the index watermark, through
  `/health` and the CLI.

**Non-goals (this round)**
- Intraday decisions, tick data or sub-minute latency.
- An LLM answer-generation layer. The citation validator stays, so one can be added later.
- Generic non-financial document collections (policies, emails). Modules are kept separate so this stays
  possible, but no generic entity model is built now.
- Non-US markets.
- Any change to AEGIS's forecasting models, MARL or their gates.
- Shipping or redistributing any news data.

**Anti-goals (failure even if it "works")**
- Any lookahead: a result at cutoff T containing anything not ingested and indexed by T.
- A source failing silently, so a stale index looks fresh.
- Secrets or the SEC contact written to files, logs or the ledger.
- Changing AEGIS's frozen historical results without saying so (see §8).
- Claiming news improves forecasts before a pre-declared gate says so.

## 3. Constraints

- Python 3.12. Keep the current stack: DuckDB for the index, SQLite in WAL mode for the cache,
  `sentence-transformers` with `BAAI/bge-base-en-v1.5`, httpx and FastAPI. Windows and Linux.
- **DuckDB allows one writing process per file**, and a read-only connection from another process cannot
  open the file while a writer holds it. This shapes §5.3.
- Rate limits:
  - the SEC allows 10 requests a second and needs a contact in the User-Agent;
  - Alpaca's limit depends on the plan.
- Data rights:
  - Alpaca/Benzinga, FNSPID and FinBERT are licensed for non-commercial use only;
  - every source must declare its licence in configuration;
  - only allowlisted sources are retrievable (rule H10).
- The existing hard rules H1–H10 in `docs/RAG.md` §2 carry over unchanged in meaning.
- The package is licensed Apache-2.0 (owner's decision, §10). The rest of the repo has no licence yet.

## 4. Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | **Package inside this repo** at `packages/pitrag/`, with its own `pyproject.toml`. AEGIS depends on it. Installable elsewhere with `pip install "git+https://github.com/AdityaRaj80/FinMARL#subdirectory=packages/pitrag"`. | One repo and one history. AEGIS's tests guard the extraction. It can move to its own repo later with `git subtree split`. | **Chosen** |
| B | A separate `pitrag` repository now | Cleanest for reuse, but two repos to keep in sync while AEGIS still changes it. Cross-repo PRs. | Later, once the API is stable |
| C | Refactor `aegis.retrieval` in place | Fastest, but other projects would have to import `aegis` and its configs. Fails G1. | Rejected |

The owner handed the how to the assistant; A is the assistant's call.

## 5. Design

### 5.1 Package layout

```text
packages/pitrag/
  pyproject.toml            # extras: [serve] fastapi/uvicorn, [embed] sentence-transformers/torch
  src/pitrag/
    config.py               # Settings loaded from a YAML file and the environment (secrets: environment only)
    entities.py             # Registry: ticker -> name, aliases, CIK, sector (SEC SIC code), overrides
    records.py              # The NewsRecord / FilingRecord dataclass every source emits
    sources/
      base.py               # Source protocol: fetch(since, entities) -> list[Record]; name; licence
      alpaca.py             # REST news with bodies; paging; FB->META-style renames via the registry
      sec.py                # submissions API + 8-K exhibit fetch (from aegis.ingest and PR #7)
      rss.py                # press-release wire RSS; ticker tagging via the registry
    store.py                # append-only raw store (one JSONL per source per day), de-duplicated by id
    corpus.py               # cleaning, chunking, templates, clusters, injection flags (from aegis)
    index.py                # DuckDB schema; build() for bulk, append() for live; embed()
    search.py               # Retriever (from aegis), parameterised by registry, policy and sources
    evidence.py             # ledger, citations, conflicts, confidence (from aegis; general)
    finance/
      numbers.py            # EPS and revenue extraction (from aegis evidence.py)
      filings.py            # filing verification (from aegis sec.py)
    features.py             # daily point-in-time features per ticker (G7)
    service.py              # FastAPI app
    cli.py                  # `pitrag ingest|backfill|embed|serve|features|verify|status`
  tests/
```

`src/aegis/retrieval/` becomes thin re-exports plus the AEGIS-specific settings: the 25-stock universe, the
alias overrides and the development-cutoff policy. Existing imports such as `aegis.retrieval.search.Retriever`
and `aegis.retrieval.evidence.Ledger` keep working, and every AEGIS test keeps passing.

### 5.2 Configuration and the entity registry

One YAML file per deployment, for example `pitrag.yaml`:

```yaml
data_dir: D:/pitrag-data           # index, cache, raw store, ledger
universe:                          # tickers; optional per-ticker overrides
  - AAPL
  - MSFT
  - {ticker: META, aliases: [facebook], former: [FB]}
sources:
  alpaca: {enabled: true, licence: "non-commercial research", poll_minutes: 10}
  sec:    {enabled: true, licence: "public domain (SEC)",    poll_minutes: 10}
  rss_businesswire: {enabled: false, licence: "...", url: "..."}
decision_time: "17:00 America/New_York"
embed_model: BAAI/bge-base-en-v1.5
max_cutoff: null                   # policy hook: a date, or a callable injected by the host project
```

- **Registry:** loads SEC `company_tickers.json`, cached and refreshed weekly, to get the CIK and official
  name. It loads the SIC code from the submissions API and uses it as the default sector, which the `market`
  view needs.
- **Aliases:** derived from the official name by dropping suffixes such as Inc, Corp, Co, Holdings, Class A
  and "The", plus any overrides. AEGIS's hand-written `ALIASES` become its overrides.
- **One-letter tickers:** the current special handling ("NYSE: C" or "$C" only) stays.
- **Secrets** (`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`, `SEC_USER_AGENT`) come only from the environment.
- **Cutoff policy:** `check_dev_cutoff` becomes a host-supplied callable. pitrag has no built-in 2022 wall.

### 5.3 Live indexing and the point-in-time guarantee under appends

**Availability time.** Every record gets `available_at`. In live mode it is
`max(published_utc, fetched_at_utc)`, following PR #7's rule: after go-live, an item is usable only from when
it was fetched. Backfilled history uses the provider's timestamp rules, as in AEGIS today, and is flagged
`backfilled`. A chunk is searchable only once its row **and** its vector are committed together, so the
effective availability is `max(available_at, indexed_at)`. Consequence: anything ingested after time T has
effective availability after T, so no later ingest can change a result at cutoff T. That is G3.

**Drop the "chunk id equals availability order" shortcut.**
- Candidates, BM25 statistics (N, average length, document frequency) and the final guard all filter on
  `effective_available_at <= cutoff` directly.
- Chunk ids stay as insertion order, for tie-breaks only.
- Templates and clusters depend only on earlier items, so live appends in availability order compute them
  incrementally, with the same rules as today.

**Edits.** An article updated after it was first ingested is stored as a new version with its own
availability. The old version stays retrievable for cutoffs before the edit, which is rule H3 applied live.

**Process model.** It follows from the DuckDB single-writer rule:
- **Service mode, for live use:** `pitrag serve` is the only process that opens the index. It runs the
  scheduler (poll sources → raw store → chunk → embed on CPU → append) and answers retrieval over HTTP. Other
  processes, including AEGIS's live runner, call the HTTP API. Appends are short transactions, and retrieval
  calls are served between them.
- **Library mode, for backtests and research:** `Retriever(...)` opens an index read-only in-process, as
  today, with no writer running. Typically this is a frozen snapshot copy of the live index, or a
  backfill-built index.
- The raw store (JSONL) is the source of truth. The index can always be rebuilt from it with `pitrag backfill
  --rebuild`, which must give identical results to the incremental path (test T4).

**Cache.**
- Results for a cutoff at or before the index **watermark** (the latest moment covered by a completed ingest)
  can never change, so they are cached under (config version, model, ticker, cutoff, view, query, k).
- Calls for a cutoff after the watermark are answered but not cached, and the response says
  `"complete": false`.
- Today's whole-corpus `built_at` is no longer in the cache key.

**Live and research indexes are separate, and the live index never rewrites its past.** *(Assistant's call,
after the builder check.)*
- Once an index is live, every item entering it gets fetch-time availability, whatever its publication time.
  That applies to a ticker added to the universe, a newly enabled source, and history a provider fills in
  late. The original publication time is kept as metadata and the item is flagged `backfilled`.
- So the live index only ever appends past its watermark, and cached complete results never change.
- `pitrag backfill --source alpaca --from 2016-01-01` fetches history into the raw store, then bulk-builds a
  separate **research index** using provider timestamps, with the GPU when available. That index is opened in
  library mode for backtests. It never replaces the live index.
- **Watermark** = the latest time T such that every enabled source has completed a poll whose
  `fetched_at_utc` ≥ T. L0's "no point-in-time violations" means: no returned item has effective availability
  after the cutoff, and no cached result at or before the watermark ever changes.

**Vectors are reused, never recomputed.** *(Assistant's call.)* Vectors are keyed by chunk-text hash, as
today, and persisted with the raw store. A rebuild reuses every stored vector and embeds only new texts, so
CPU and GPU rounding differences cannot make T4 fail. T4's "byte-identical" applies with stored vectors
reused.

**Edits keep both versions.** *(Assistant's call.)*
- An updated article is stored as a new version (`doc_id`, `version`) with its own fetch-time availability.
- Retrieval collapses versions per `doc_id` and returns the latest version available at the cutoff.
- Before the edit is available, only the old version can appear. This is H3 applied live. In the research
  index, H3's existing "first decision after `updated_utc`" rule is kept unchanged.

### 5.4 Sources

- **Alpaca:** REST `v1beta1/news` with `include_content=true`, paged. Bodies are stored in the local raw
  store only. A websocket stream is optional and left to the builder; 10-minute polling is enough for a daily
  decision.
- **SEC:** the submissions API for 8-K, 10-Q and 10-K, plus 8-K Item 2.02 exhibit text, which filing
  verification needs. Reuse PR #7's exhibit fetch. Stay within 10 requests a second.
- **Press-release RSS:** at least one wire, for example GlobeNewswire or Business Wire company feeds. Tickers
  are tagged from the item's own ticker field where present, otherwise by registry name match.
- **Rights are allowlisted by source and upstream provider**, not by source alone. Every record carries
  `source` (for example `alpaca`) and `provider` (for example `benzinga`, or `fiscal.ai` after Alpaca's
  November 2026 change), and the allowlist key is the pair. Providers not yet cleared in `DATA_RIGHTS.md` are
  stored but kept out of retrieval and features. Alpaca's current provider, fiscal.ai, is cleared (§10).
- Each source returns records with `fetched_at_utc`. A source that is off, failing or stale shows that in
  `/health`.
- **Stale-news fail-safe:** if a source's lag exceeds its threshold, `/health` reports `degraded`. A consumer
  such as AEGIS can then block news-dependent buys, as PR #7 already does.

### 5.5 Service and CLI

| Endpoint | Purpose |
|---|---|
| `POST /retrieve` | `{ticker, cutoff, view, query, k}` → items, as `Retriever.retrieve` returns them today, plus `complete` |
| `POST /citations/validate` | `validate_citations(claims, result)` |
| `GET /features?date=&tickers=` | G7 features at that day's 17:00 cutoff |
| `GET /health` | per-source last success, lag, errors, index watermark, counts |
| `GET /ledger/verify` | recompute the hash chain |

- The service binds to 127.0.0.1 by default, with no authentication. A remote bind needs an explicit flag
  and a token taken from the environment.
- **CLI:**
  - `pitrag ingest --once | --every 10m`;
  - `pitrag backfill`;
  - `pitrag embed`;
  - `pitrag serve`;
  - `pitrag features --from --to --out file.parquet`;
  - `pitrag status`;
  - `pitrag verify`.
- **Scheduling:** documented for Windows Task Scheduler and cron. No always-on GPU.

### 5.6 Forecast features (G7)

Per ticker and decision date, at the 17:00 New York cutoff, computed only from effectively available items:
- stories in the last 1 and 5 sessions;
- the burst z-score against the trailing 63 sessions (as AEGIS `news_z`);
- a filing-event flag and days since the last 8-K Item 2.02;
- the number of verified and contradicted figures in the last 5 sessions;
- the share of items flagged hindsight, template or edited.

The features are deterministic and stored with the config version. No sentiment model is in the default
feature set, because gate N0 found FinBERT added nothing over counts. A sentiment column can be added behind
a flag.

### 5.7 Latency targets (CPU only, 25–300 tickers)

| Step | Target |
|---|---|
| Fetch → appended and searchable | ≤ 60 s per poll batch of ≤ 500 items |
| End to end, publication → searchable | ≤ 20 min at 10-minute polling |
| Cold `retrieve` on a 1M-chunk index | ≤ 2.5 s (today's 0.8–2.3 s) |
| Cached `retrieve` | ≤ 20 ms |
| 17:00 feature export for 300 tickers | ≤ 2 min |

## 6. Tests and acceptance gate "L0"

Everything runs on synthetic fixtures unless noted, like today's R0 tests.

- **T1:** all R0 tests from `docs/RAG.md` §7, ported to pitrag, pass.
- **T2 (append safety):** retrieve at cutoff T, append items available after T (including an edit of an
  existing article), retrieve again: identical ids and scores. Property-tested over random append orders.
- **T3 (indexing lag):** an item whose vector is not yet committed is never returned, even if its
  `available_at` has passed.
- **T4 (rebuild equivalence):** rebuilding from the raw store gives byte-identical results to the
  incremental index on a fixed query set.
- **T5:** the registry resolves names, CIKs and SICs for a 300-ticker list from a recorded SEC file. Renamed
  tickers (FB→META) resolve.
- **T6:** sources against recorded responses through `httpx.MockTransport`: paging, de-duplication, bodies,
  rate limiting and failure reporting.
- **T7:** service endpoints, the localhost-only default, and 422 on bad input.
- **T8 (AEGIS equivalence):** the AEGIS suite passes unchanged. On the real historical index, a fixed sample
  of 200 past ledger calls returns identical items, or every difference is listed and explained in the PR
  (§8).
- **T9:** the feature export is deterministic and point-in-time: adding future items changes no past row.

**L0, declared now:**
- T1–T9 pass;
- then a **7-day unattended live run** on AEGIS's 25 tickers plus a second, unseen list of at least 50 S&P
  500 names, with:
  - no point-in-time violations;
  - no duplicate records;
  - the ledger verifies;
  - median publication-to-searchable time ≤ 20 min;
  - every source outage visible in `/health` within one poll.

## 7. Delivery order

1. Merge PR #6 and PR #7 first. PR #7 changes `ingest.py` and adds the forward index and exhibit fetch,
   which pitrag absorbs.
2. Create the package skeleton, then move the general code (corpus, index, search, evidence) with AEGIS
   re-exports. The AEGIS suite stays green (T1, T8).
3. Registry and config (T5).
4. Effective-availability filtering and `append()` (T2–T4).
5. Sources and the raw store (T6).
6. Service, CLI and health (T7).
7. Features (T9).
8. A 7-day live run, then a report in `reports/pitrag_live.md`.

Each of steps 2–7 is its own PR.

## 8. Effect on AEGIS's frozen results

Moving from the chunk-id shortcut to filtering on availability time is meant to give the same results on the
historical index. The historical index has no live `indexed_at`, so effective availability equals
`available_at` there. AEGIS's sector map and aliases go in as registry overrides, so the `market` view's peers
are unchanged. If T8 finds any difference, the PR must list it. AEGIS's archived replay and MARL results are
not rerun as part of this work.

**PR #7's forward runner stays as it is in this work.** *(Assistant's call.)* Its committed `PROTOCOL.md` is
frozen, and moving it onto the pitrag service needs a new protocol. It keeps its own in-process forward index.
The L0 live run uses a separate pitrag service and index. Moving the forward runner onto pitrag is a later
step, with its own protocol committed first.

## 9. Left to the builder

- Exact DuckDB schema and indexes, as long as the latency targets hold.
- Whether to use the Alpaca websocket in addition to polling.
- Which press-release wire to implement first.
- How suffixes are stripped when deriving aliases, provided T5 passes.
- Internal module boundaries within the layout in §5.1.

## 10. Decisions still needed from the owner

- **Licence for `pitrag`: decided 2026-12-01, Apache-2.0.** The package ships its own
  `packages/pitrag/LICENSE` (Apache-2.0 text) and declares `license = "Apache-2.0"` in its `pyproject.toml`,
  added in delivery step 2. This covers the package code only. The rest of the FinMARL repo stays unlicensed
  until decided separately, and no data or model weights are covered.
- **Alpaca's current news provider (fiscal.ai, since November 2026): cleared by the owner on 2026-12-01.**
  - It is cleared for the same use as the existing Alpaca news: local, non-commercial research.
  - In the sources step (§7 step 5), after PR #7 merges, the pair (`alpaca`, `fiscal.ai`) is added to
    `docs/DATA_RIGHTS.md` and to the allowlist.
  - The `not yet audited` label stays as a timestamp-quality flag, not a rights flag: fiscal.ai's timing has
    not been audited the way the Benzinga history was. Fiscal.ai items are retrievable and count towards
    features and the L0 live run.
  - Commercial or employer use still needs that provider's own terms checked first.

## 11. Builder check (2026-12-01)

A fresh reviewer read this document as a builder. It asked six questions:
- Four are settled above as the assistant's calls: backfill and the watermark on a live index, embedding
  reuse in T4, edit versions, and the forward runner's scope.
- One is answered from the project: AEGIS's sectors become overrides.
- One was the owner's: provider rights. It was decided on 2026-12-01 (§10).
