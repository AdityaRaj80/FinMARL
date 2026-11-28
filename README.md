# FinMARL / AEGIS

Research prototype for point-in-time stock forecasting, news features and paper
portfolio decisions. The current implementation covers the data foundation,
price-only baselines, TFT/PatchTST comparison, forecast calibration and a first
news-feature experiment. RAG, learned trading agents, continual learning and the
application are planned work.

## Jury review

The review found and corrected code/math defects, but **the historical cohort remains
selection-biased**: 60 past constituents with available prices were silently omitted
through a current-sector lookup, in addition to 111 missing-history names. Published
scores are conditional on the frozen legacy cohort. Future selection now requires
dated historical-sector evidence; the existing cohort was not silently changed.
FNSPID also has seven unresolved exact-timestamp clock disagreements affecting 11 records; primary experiments use Alpaca only. See the [jury findings and fixes](reports/jury_review.md).

The [local 2015 liquidity audit](reports/local_liquidity.md) found complete OHLCV
for 45 of the 111 missing/insufficient-history names. Forty-four are provisional
liquidity candidates after the existing share-class filter; direct candidate
corroboration and historical sectors remain open. The frozen cohort is unchanged.

## Current results

- Price features predict volatility; reliable return prediction and trading
  outperformance have not been demonstrated.
- TFT beat PatchTST but did not clear the full acceptance criteria. LightGBM and
  pooled HAR remain the defaults.
- Rolling calibration improves TFT's 2022 nominal 90% interval coverage from
  84.5% to 87.3%; uncertainty remains imperfect.
- Frozen FinBERT late fusion and the impact head failed the news gate. A small
  LightGBM news-feature gain is matched by simpler count/event features.
- Development uses 2019–2022 folds. The frozen 2023 market holdout stays unused.

Read the [project status](docs/PROJECT_STATUS.md), [reproducibility check](reports/reproducibility.md),
[baselines](reports/baselines.md), [forecaster comparison](reports/forecasters.md),
[calibration](reports/calibration.md), and [news experiment](reports/news.md).

## Setup and checks

Use Python 3.12 or newer in a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

For news modelling, install `requirements-news.txt` and follow the commands in the
news report. GPU support depends on the PyTorch wheel for your machine; the research
run used an RTX 5060 laptop GPU. Tests on synthetic fixtures work without the private
data; real-data integration tests skip when local prices are absent.

## Local inputs and rights

Large datasets, downloaded model weights, raw text and private review sheets are
excluded from Git. This repository contains code and aggregate evidence, not the
licensed inputs. See the [rights register](docs/DATA_RIGHTS.md) before obtaining or
using data or weights. The news reproduction also needs locally trained TFT
checkpoints; train them with `python scripts/run_forecasters.py --train` after
building the local canonical tables.

The original publisher-date audit remains open: 2 of 120 sampled dates have
corroborating publisher metadata; 118 need independent evidence. Models and
strategies remain research/paper-trading components.
