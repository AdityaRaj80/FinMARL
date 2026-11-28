# 90-second demo video: script (draft, Step 8a)

Record the dashboard (`uvicorn aegis.api:app --app-dir src`, then http://127.0.0.1:8000/) and
`python scripts/redteam.py` in a terminal. Every shot shows the replay banner: no shot presents replayed data as
live.

| Time | Screen | Voice-over |
|---|---|---|
| 0:00–0:10 | Dashboard top, replay banner visible | "AEGIS forecasts 25 US stocks, checks the news against SEC filings, and paper trades under hard limits. Everything here is a replay of 2019 to 2022." |
| 0:10–0:25 | Pick MSFT and a date; the forecast tiles and sources table | "At 5 pm each day it forecasts the 5-day return and volatility, using only news it could have seen by then. Each headline shows when it became usable." |
| 0:25–0:40 | Agent trace table | "Every decision is logged in a hash-chained ledger: what was checked, what was blocked and why, and what happened next." |
| 0:40–0:55 | NAV chart, fixed rule against MAPPO | "We trained multi-agent reinforcement learning to manage the evidence checks and the sizing. It looked cheaper, but only because it held less. The simple fixed rule stays." |
| 0:55–1:20 | Terminal: `redteam.py` printing four HELD lines | "Four attacks: a stalled news feed, an article whose revenue figure contradicts the filing, an agent spamming the auditor, and a sudden volatility regime. Each safeguard held." |
| 1:20–1:30 | Scorecard page | "The engineering is reproducible to the byte. The trading edge isn't there, and we report that honestly." |
