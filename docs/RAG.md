# Point-in-time RAG (status Step 4, gate R0)

**Date:** 2026-11-28. Covers `PROJECT_STATUS.md` §3.7 and Step 4. Code: `src/aegis/retrieval/`.

## 1. Contract

`retrieve(ticker, cutoff, view, query, k=8, agent=None, reason=None)` returns ranked
evidence that was **available at `cutoff`**, with citations, merged duplicates, flagged
conflicts, the SEC filing check and a `confidence` per item. The same inputs always give the same output, and results are cached by corpus
version, so a replay costs a lookup. Every call is written to an append-only, hash-chained
evidence ledger. Any number of Retrievers, in one process or several, may share the index,
the cache and the ledger.

## 2. Hard rules

| # | Rule | Why |
|---|---|---|
| H1 | Filter `available_at <= cutoff` **before** scoring; a final guard raises if anything later slips through. | design rule 1 |
| H2 | Keyword statistics (N, average length, document frequency) come only from chunks available at the cutoff. | a future article must not change a past score |
| H3 | A stored snapshot edited after its decision (`updated_utc > eligible_at_utc`) is available only from the first decision after `updated_utc`. This covers the headline **and** the body. | same rule as `news.eligible_headlines`; affects 1,134 articles |
| H4 | Story clusters are assigned in availability order, so a cluster depends only on earlier articles. | H1 |
| H5 | Exact search, fixed tie-break `(score desc, available_at desc, chunk_id)`, and cached query vectors. | replays must reproduce |
| H6 | No LLM in the evidence path. Numbers are extracted by rules. | design rule 2 |
| H7 | Article text is data. Instruction-like text is flagged and returned only as data. | status §3.7 |
| H8 | Development calls refuse cutoffs after 2022-12-31 (`aegis.data.check_dev_cutoff`). The holdout must be asked for explicitly. | frozen 2023 test |
| H9 | Tickers are checked against the universe and all SQL values are bound parameters. | agents choose the ticker |
| H10 | Only sources cleared in `docs/DATA_RIGHTS.md` (`ALLOWED_SOURCES`: `alpaca`, `fnspid`) can be candidates, filtered before scoring like H1. | status §3.7 "data rights allowed" |

## 3. Corpus and chunks

- **Unit:** one canonical article (`is_canonical`), 265,556 in all. It carries its tickers with per-ticker `relevance`.
- **`available_at`:** `eligible_at_utc`, delayed by H3 where the snapshot was edited afterwards. If the article has several tickers, the latest eligibility wins.
- **Flags:** `hindsight`, `edited`, `template` (the same headline shape was seen at least 3 times before), `suspicious_instruction`.
- **Headline chunk:** `TICKERS | date | publisher | headline [| summary]`.
- **Body chunks:** about 1,200 characters with 150 overlap, split on sentences, each prefixed with the headline, at most 12 per article.
- **Clusters:** MinHash over word 3-grams of the headline and the first 600 body characters, Jaccard 0.7. An article joins the earliest similar article from the previous 7 days.

## 4. Index (`data/rag/aegis_rag.duckdb`)

| Table | Contents |
|---|---|
| `docs`, `doc_tickers` | article metadata, flags, tickers and relevance |
| `chunks` | `cid` (availability order), `chunk_id`, `doc_id`, `kind`, `text`, `text_hash`, `available_at`, `cluster_id`, `n_terms` |
| `postings` | `(term, cid, tf)` for point-in-time BM25 |
| `vectors` | `(text_hash, vec)`, keyed by **content**, so rebuilding chunks never throws embeddings away |

`cid` follows availability order, so "available at the cutoff" is exactly `cid <= cutoff_cid`.
Vectors from the earlier `rag.duckdb` (same model and chunk text) are imported by text hash
instead of being recomputed. That build had embedded only 450,560 of 983,056 chunks, so the
rest are embedded here (`index embed`, resumable).

**pitrag schema 2.** Retrieval now runs on the `pitrag` package (`packages/pitrag`), which reads only
schema-2 indexes (per-chunk `eff_at`, an index kind and a watermark). An existing `data/rag` index built
before it is refused with a "rebuild" error: rebuild both with `python scripts/build_rag.py tables` and
`python scripts/build_rag.py sec-index`. Vectors are keyed by text hash and are kept, so nothing is
re-embedded. After the rebuild, run the equivalence check T8 (`python scripts/pitrag_equivalence.py`),
which compares retrieval results before and after the move to pitrag.

## 5. Retrieval

```
candidates = view filter AND cid <= cutoff_cid AND source allowed   H1, H10
keyword    = BM25 (k1 1.2, b 0.75), stats from cid <= cutoff     H2
dense      = exact cosine, bge-base-en-v1.5
fuse       = reciprocal rank fusion (k = 60) of top 100 + top 100
collapse   = best chunk per article, then per story cluster (cluster size reported)
guard      = raise if any result is after the cutoff
evidence   = span, numbers, source, URL, times, flags, conflicts
filing     = SEC release check (sec.verify), when the filings index exists
confidence = rule-based score per item (evidence.confidence)
ledger     = hash-chained record of the call: ids, scores, filing status, confidence
```

Results are stored in `data/rag/rag_cache.sqlite`, keyed by (index file, build time, model,
vector count, ticker, cutoff, view, query, k). The query vectors live there too. It's SQLite
in WAL mode because DuckDB lets only one process open a file for writing. A cold call takes
0.8 s (`event`) to 2.3 s (`analog`) on the full index; a cached one takes about 10 ms.

| View | Filter |
|---|---|
| `company` | the ticker's `headline` and `lead` rows, last 90 days |
| `event` | the ticker's `headline` and `lead` rows, last 72 hours |
| `market` | the ticker's `context` rows plus the same sector's stocks, last 7 days |
| `analog` | any ticker's `headline` and `lead` rows older than the cutoff minus 30 days |

On 286 earnings events from 2016–2022 (`event` view, k = 8, silver labels), hybrid search
reaches MRR 0.807 and nDCG@8 0.750, against 0.750 and 0.705 for keyword search alone
(`scripts/build_rag.py eval`).

There's no reranker. In the earlier bake-off, the cross-encoder pulled every hybrid back to the same score.

## 6. Evidence, conflicts, citations

- **Numbers:** EPS and revenue values come only from sentences that name the company. A value counts as
  **reported** only when nothing around it says otherwise. Everything else is tagged and never causes a conflict:
  - `_estimate`: the sentence is a forecast ("expects", "is expected to", "to report", "sees", "guidance"), or the
    value follows "beats", "misses", "vs" or "versus", or "Est." / "estimate" follows it;
  - `_prior`: the value follows "from" ("Up From $(5.26)"), or an earlier period is named ("same quarter last year");
  - `_other`: annual, full-year or segment figures ("International net sales"), and change amounts ("increased $100 million").
  - Sentences with more than 6 figures are tables of past quarters and are skipped. Percentages are growth rates
    and are skipped. `$(5.26)` is negative, "46 cents" is $0.46, and "Q2" or "FY18" are not numbers.

  Precision comes first: a missed figure only costs a check, while a mislabelled one raises a false conflict.
- **Conflicts:** the same ticker, metric and unit with reported values that differ by more than 2% within one result set.
- **Filing cross-check:** the latest SEC 8-K Item 2.02 release available at the cutoff, no older than 100 days.
  A reported value is `verified` if the release states that figure anywhere (EPS to the cent, ignoring sign since
  releases write "loss of $0.15"; revenue within 1%, including tables stated in millions), and `contradicted` if it
  doesn't. Estimates, earlier periods and annual figures are `unverifiable`. `retrieve()` runs this check itself
  whenever `data/rag/aegis_filings.duckdb` exists (`Retriever(filings=None)` turns it off; items then say
  `not_checked`). The filings build time is part of the cache key.
- **Confidence:** a rule-based score in [0, 1] that helps agents rank items. It isn't a calibrated probability.
  It starts at 0.5 for a wire story or 0.9 for a filing. Then:
  - +0.05 for each extra copy in the story's cluster, up to +0.1;
  - +0.3 if the filing verifies a figure, −0.3 if it contradicts one;
  - −0.15 for a conflict with another result;
  - −0.1 for `hindsight`, and −0.05 each for `template` and `edited`;
  - instruction-like text scores 0.

  On 40 real events, verified items average 0.79, unverifiable 0.49 and contradicted 0.20.
  The weights are in `evidence.CONFIDENCE`.
- **Citations:** `validate_citations(claims, result)` accepts a claim only if:
  - every cited chunk is in that call's result;
  - every quoted span appears verbatim in the cited chunk;
  - every number in the claim matches a number in the cited evidence.
- **Ledger:** each record stores the previous record's hash. `verify_ledger()` recomputes the chain, so an edited or deleted record is detected.
  Each append takes a cross-process lock (`ledger.jsonl.lock`) and chains onto the last record on disk, so
  several Retrievers or processes can write to one ledger. Each record notes whether it came from the cache.

## 7. Gate R0 tests (synthetic fixtures; no private data needed)

| Test | Passes when |
|---|---|
| Future document | A planted future article is never returned, at any cutoff. |
| Point-in-time scoring | Adding future documents changes no past score. |
| Edited snapshot | Before the edit's decision, neither the headline nor the body appears. |
| Duplicates | Copies of one story return as 1 result, with `cluster_size` equal to the number of copies. |
| Prompt injection | An instruction-like headline comes back only as flagged data. |
| Determinism | The same call twice gives identical ids and scores. |
| Conflicts | A planted contradicting EPS is flagged; an estimate is not. |
| Real sentences | 15 wire sentences that raised false conflicts before: only the quarter's reported figures count. |
| Filing figures | Figures are found in release prose and in tables stated in millions. |
| Data rights | An article from a source outside the allowlist is never returned. |
| Filing check in `retrieve()` | Items come back `verified` or `contradicted`, a verified item outranks plain and contradicted ones on confidence, and the ledger records both. |
| Shared ledger and cache | Two Retrievers and a second process write one valid chain, and a repeated call is served from the cache. |
| Filing check | A wrong EPS is `contradicted` and the right one `verified`; a filing is never used before its decision. |
| Citations | A cited id missing from the result, an invented quote or an invented number is rejected. |
| Ledger | Editing a ledger line breaks verification. |
| Holdout | A 2023 cutoff raises unless the holdout is requested explicitly. |

## 8. Known limits

- The embedding model was pretrained on web text that includes post-2015 events. That's parametric knowledge, not retrieval leakage, but it is reported.
- News comes almost entirely from one wire (Benzinga and nasdaq.com), so independent contradiction mostly comes from SEC filings.
- FNSPID ends in 2023, so the corpus thins out from 2024.
- The filing check finds an EPS figure in 93.6% of the 1,231 releases and a revenue figure in 99.8%.
  The weakest is META at 65% EPS. Releases without a figure give `unverifiable`, never `verified`.
- On 40 real earnings events (258 results), 4 results carry a conflict flag and 1 is contradicted by the filing.
  The cases left are mostly a different quarter's figure quoted as background ("For the first quarter, Meta
  reported EPS of $2.72" in a Q2 preview). That figure was reported, just not this quarter.
