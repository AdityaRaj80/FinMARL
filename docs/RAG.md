# Point-in-time RAG (status Step 4, gate R0)

**Date:** 2026-11-28. Covers `PROJECT_STATUS.md` §3.7 and Step 4. Code: `src/aegis/retrieval/`.

## 1. Contract

`retrieve(ticker, cutoff, view, query, k=8, agent=None, reason=None)` returns ranked
evidence that was **available at `cutoff`**, with citations, merged duplicates and flagged
conflicts. The same inputs always give the same output. Every call is written to an
append-only, hash-chained evidence ledger.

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

## 5. Retrieval

```
candidates = view filter AND cid <= cutoff_cid                 H1
keyword    = BM25 (k1 1.2, b 0.75), stats from cid <= cutoff     H2
dense      = exact cosine, bge-base-en-v1.5
fuse       = reciprocal rank fusion (k = 60) of top 100 + top 100
collapse   = best chunk per article, then per story cluster (cluster size reported)
guard      = raise if any result is after the cutoff
evidence   = span, numbers, source, URL, times, flags, conflicts
ledger     = hash-chained record of the call and its result ids
```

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

- **Numbers:** EPS and revenue values come only from sentences that name the company. Values next to "estimate", "expected", "consensus" and similar words are tagged `*_estimate` and never cause a conflict.
- **Conflicts:** the same ticker, metric and unit with reported values that differ by more than 2% within one result set.
- **Filing cross-check:** the latest SEC 8-K Item 2.02 release available at the cutoff, no older than 100 days. A matching figure within 2% gives `verified`, no match gives `contradicted`, and anything without comparable figures is `unverifiable`.
- **Citations:** `validate_citations(claims, result)` accepts a claim only if:
  - every cited chunk is in that call's result;
  - every quoted span appears verbatim in the cited chunk;
  - every number in the claim matches a number in the cited evidence.
- **Ledger:** each record stores the previous record's hash. `verify_ledger()` recomputes the chain, so an edited or deleted record is detected.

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
| Filing check | A wrong EPS is `contradicted` and the right one `verified`; a filing is never used before its decision. |
| Citations | A cited id missing from the result, an invented quote or an invented number is rejected. |
| Ledger | Editing a ledger line breaks verification. |
| Holdout | A 2023 cutoff raises unless the holdout is requested explicitly. |

## 8. Known limits

- The embedding model was pretrained on web text that includes post-2015 events. That's parametric knowledge, not retrieval leakage, but it is reported.
- News comes almost entirely from one wire (Benzinga and nasdaq.com), so independent contradiction mostly comes from SEC filings.
- FNSPID ends in 2023, so the corpus thins out from 2024.
- The filing check finds a comparable EPS figure in 86.4% of the 1,231 releases and revenue in 76.6%.
  The weakest is AMT at 29% EPS: it's a REIT that leads with AFFO per share. Releases without a
  figure give `unverifiable`, never `verified`.
