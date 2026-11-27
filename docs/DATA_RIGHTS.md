# Data and model rights register

Checked 2026-11-28. This register records the project's conservative handling rules;
it does not grant permissions missing from a provider agreement. Research runs use
the existing local snapshot. Code and aggregate evaluation tables may enter Git;
article text, downloaded prices, per-article features and downloaded weights stay local.

| Material | Primary evidence | Project handling | Release action still needed |
|---|---|---|---|
| Alpaca historical news / underlying publishers | [Alpaca terms](https://s3.amazonaws.com/files.alpaca.markets/disclosures/library/TermsAndConditions.pdf), [news documentation](https://docs.alpaca.markets/us/docs/historical-news-data) | Local research snapshot only. API availability is not a redistribution licence. Keep headlines, bodies, URLs, caches and article-level vectors out of Git. Retain attribution locally. | Confirm account and publisher-specific rights before serving text, public redistribution or commercial use. |
| FNSPID | [Dataset repository and licence](https://github.com/Zdong104/FNSPID_Financial_News_Dataset), local `FNSPID_data/README.md` | Local README declares CC BY-NC 4.0 and prohibits commercial use without permission. Cite Dong et al., 2024. Underlying publishers retain their rights; do not redistribute news here. | Verify upstream and publisher permissions for any proposed distribution. |
| Yahoo prices downloaded with yfinance | [yfinance's data-use notice](https://ranaroussi.github.io/yfinance/), linked Yahoo terms | Research/educational use; Yahoo's API is described as personal-use only. The library's software licence does not license the price data. Keep the frozen snapshot private. | Obtain suitable data rights before commercial deployment or publishing raw prices. |
| ProsusAI/finbert weights | [Model card](https://huggingface.co/ProsusAI/finbert), revision `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031` | Current card declares CC BY-NC-SA 4.0. Non-commercial research only, attribution to Prosus/MIH AI B.V. and Araci (2019). No fine-tuning here. Weights and embeddings stay local. | Commercial use needs separate permission or a suitable alternative; check share-alike obligations before distributing adaptations. |
| SEC filing metadata | [SEC developer resources](https://www.sec.gov/about/developer-resources) | Cache filing acceptance metadata locally; follow SEC fair-access requirements and identify the client when fetching. | Do not infer publisher/news rights from SEC access. |

## Snapshot and model provenance

Alpaca announced a provider change away from Benzinga in November 2026
([provider discussion with Alpaca staff](https://forum.alpaca.markets/t/news-feed-changes/20059)).
The frozen October snapshot is not silently refreshed or mixed with a new provider.
Any new ingestion must be audited again for coverage, timestamps, edits and licence terms.

FinBERT is a pre-existing language model, not a model actually available throughout
the 2016–2022 trading simulation. The dates of its training corpus are not fully
audited here. Historical news experiments therefore measure retrospective research
performance, not a deployable-at-the-time strategy. No 2023 market outcomes are used.

## Citation

Dong, Fan and Peng (2024), *FNSPID: A Comprehensive Financial News Dataset in Time Series*,
arXiv:2402.06698. Araci (2019), *FinBERT: Financial Sentiment Analysis with Pre-trained
Language Models*, arXiv:1908.10063.
