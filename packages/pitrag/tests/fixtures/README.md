# Fixtures

- `company_tickers_300.json`: 300 rows sampled from the real SEC `company_tickers.json` (seed 20261201), plus the AEGIS 25 and AAPL, META, GOOGL, BRK-B, C.
- `submissions_sic.json`: only the AEGIS 25 SICs are real (from local SEC submissions files). BRK-B's 6331 is unverified. The remaining 274 are synthetic. Do not use for real SIC assertions.
- `aegis_universe_snapshot.json`: recorded AEGIS universe sector map and ALIASES. `tests/test_pitrag_registry.py` (AEGIS side) checks it against live AEGIS.
