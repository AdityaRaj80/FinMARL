# Data and model rights register

Checked 2026-11-28. This register records the project's conservative handling rules;
it does not grant permissions missing from a provider agreement. Research runs use
the existing local snapshot. Code and aggregate evaluation tables may enter Git;
article text, downloaded prices, per-article features and downloaded weights stay local.

| Material | Primary evidence | Project handling | Release action still needed |
|---|---|---|---|
| Alpaca historical news / underlying publishers | [Alpaca terms](https://s3.amazonaws.com/files.alpaca.markets/disclosures/library/TermsAndConditions.pdf), [news documentation](https://docs.alpaca.markets/us/docs/historical-news-data) | Local research snapshot only. API availability is not a redistribution licence. Keep headlines, bodies, URLs, caches and article-level vectors out of Git. Retain attribution locally. | Confirm account and publisher-specific rights before serving text, public redistribution or commercial use. |
| Alpaca news, provider fiscal.ai (`alpaca`/`fiscal.ai`) | [Alpaca terms](https://s3.amazonaws.com/files.alpaca.markets/disclosures/library/TermsAndConditions.pdf), [provider discussion](https://forum.alpaca.markets/t/news-feed-changes/20059) | Cleared by owner 2026-12-01 for local non-commercial research; timing not yet audited. Records carry the `timing_unaudited` flag. Text stays local, outside Git. | Audit coverage, timestamps and edits, and confirm terms, before serving text, redistribution or commercial use. |
| GlobeNewswire organisation RSS feeds (`rss`/`<feed name>`, e.g. `["rss", "rss_globenewswire"]`) | [GlobeNewswire RSS feeds](https://www.globenewswire.com/rss/list) and the site's terms of use | Issuer press releases, public; fetched from each organisation's feed URL and kept for local research only. Release text stays local, outside Git. Allowed per feed: the pair is `["rss", "<feed name>"]`, the feed name being the source's key in `pitrag.yaml`. | Confirm the feed terms (and issuer copyright) before serving text, redistribution or commercial use. |
| FNSPID | [Dataset repository and licence](https://github.com/Zdong104/FNSPID_Financial_News_Dataset), local `FNSPID_data/README.md` | Local README declares CC BY-NC 4.0 and prohibits commercial use without permission. Cite Dong et al., 2024. Underlying publishers retain their rights; do not redistribute news here. | Verify upstream and publisher permissions for any proposed distribution. |
| Yahoo prices downloaded with yfinance | [yfinance's data-use notice](https://ranaroussi.github.io/yfinance/), linked Yahoo terms | Research/educational use; Yahoo's API is described as personal-use only. The library's software licence does not license the price data. Keep the frozen snapshot private. | Obtain suitable data rights before commercial deployment or publishing raw prices. |
| ProsusAI/finbert weights | [Model card](https://huggingface.co/ProsusAI/finbert), revision `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031` | Current card declares CC BY-NC-SA 4.0. Non-commercial research only, attribution to Prosus/MIH AI B.V. and Araci (2019). No fine-tuning here. Weights and embeddings stay local. | Commercial use needs separate permission or a suitable alternative; check share-alike obligations before distributing adaptations. |
| SEC filing metadata | [SEC developer resources](https://www.sec.gov/about/developer-resources) | Cache filing acceptance metadata locally; follow SEC fair-access requirements and identify the client when fetching. | Do not infer publisher/news rights from SEC access. |
| SEC 8-K Item 2.02 earnings releases (EX-99.1 text) | [SEC developer resources](https://www.sec.gov/about/developer-resources), [EDGAR fair access](https://www.sec.gov/os/accessing-edgar-data) | Fetched with an identifying `SEC_USER_AGENT` from the environment (never in code), at most 10 requests per second. The text is cached in `data/external/sec/` and `data/rag/aegis_filings.duckdb`, outside Git, and used only to check news figures. Issuers may hold copyright in their press releases. | Before redistributing release text, check issuer copyright; quote short spans with the EDGAR URL. |
| BAAI/bge-base-en-v1.5 weights | [Model card](https://huggingface.co/BAAI/bge-base-en-v1.5), revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` | The card declares the MIT licence and permits commercial use. It's used frozen, for retrieval embeddings only. Weights and the article vectors (derived from licensed news) stay local. | None for the weights. The article vectors follow the news rights above. |

**Retrieval allowlist.** RAG returns text only from (source, provider) pairs listed here for this use (rule H10 in
[RAG.md](RAG.md)). A document passes when some allowed pair has its source and either `"*"` or its provider, and
this is applied before any scoring. AEGIS allows `("alpaca", "*")` and `("fnspid", "*")` (`ALLOWED_SOURCES` in
`src/aegis/retrieval/search.py`). pitrag's day-one pairs are `("alpaca", "benzinga")`, `("alpaca", "fiscal.ai")`,
`("fnspid", "*")`, `("sec", "sec")` and the GlobeNewswire RSS wire, allowed per feed as `("rss", "<feed name>")`. A new pair becomes retrievable only after it gets a
row here and is added to the configuration.

## Snapshot and model provenance

Alpaca announced a provider change away from Benzinga in November 2026
([provider discussion with Alpaca staff](https://forum.alpaca.markets/t/news-feed-changes/20059)).
The frozen October snapshot is not silently refreshed or mixed with a new provider.
Any new ingestion must be audited again for coverage, timestamps, edits and licence terms.

FinBERT is a pre-existing language model, not a model actually available throughout
the 2016–2022 trading simulation. The dates of its training corpus are not fully
audited here. Historical news experiments therefore measure retrospective research
performance, not a deployable-at-the-time strategy. No 2023 market outcomes are used.
The same caveat applies to the bge-base retrieval embeddings: the model was trained on web text
that includes events after 2015. That's parametric knowledge, not retrieval leakage; retrieval
itself is point-in-time.

## Citation

Dong, Fan and Peng (2024), *FNSPID: A Comprehensive Financial News Dataset in Time Series*,
arXiv:2402.06698. Araci (2019), *FinBERT: Financial Sentiment Analysis with Pre-trained
Language Models*, arXiv:1908.10063.

## Step 8a: serving, live ingestion and privacy (2026-11-29)

- **API and dashboard** (`src/aegis/api.py`, `ui/index.html`):
  - they run locally and show headlines, publishers and URLs from the local snapshot, never article bodies;
  - that is local research use under the rows above. Serving them to anyone else is redistribution, and needs
    the Alpaca/publisher rights in the "Release action" column first.
  - Data is read only through `aegis.data`, so nothing after 2022-12-31 is served.
- **Live ingestion** (`src/aegis/ingest.py`) stores headlines, URLs and filing metadata in `data/live/`
  (gitignored). It is off unless the keys are set, and has not been run against the live services.
- **Committed outputs hold no article text.** `reports/redteam.json` names the contradicted item by chunk id and
  keeps the extracted figure and the filing check, not the headline.
- **Privacy scan**, 2026-11-29:
  - The user's email (the SEC contact) appears in no tracked file and no past commit.
  - No tracked file assigns an Alpaca key value.
  - Keys and the SEC contact are read only from environment variables. A test checks that they never reach
    stored live records.
- **Before any public release** (Step 8b):
  - Build the public copy from a clean export: code, configs, tests, docs and aggregate reports only. Leave out
    `data/`, `graphify-out/` and local paths.
  - Agree the release with the repository owner.

## Forward paper trading (2026-11-29)

- **Article bodies:** live Alpaca news is now fetched with summaries and bodies. It is stored locally in
  `data/live/` (gitignored), like the snapshot.
- **New provider:** forward news, from Alpaca's provider after its move away from Benzinga, goes only into a
  separate forward index (`data/rag/forward_rag.duckdb`). Each item records its provider. Forward results are
  labelled "new news provider, not yet audited" until coverage, timestamps and licence terms are audited, as
  the provenance section above requires.
- **Filings:** 8-K exhibits fetched for the forward period are stored in `data/forward/filings/` (gitignored).
