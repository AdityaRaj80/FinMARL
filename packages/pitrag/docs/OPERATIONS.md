# Operating pitrag

How to run the service, keep it running across logons, and check that it is healthy.

## Secrets

Secrets are read **only from environment variables**. They never go in `pitrag.yaml`, in a scheduled task's
command line, or in logs.

| Variable | Needed for |
|---|---|
| `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` | the `alpaca` news source |
| `SEC_USER_AGENT` | the `sec` source and the first download of SEC's ticker file (e.g. `"Your Name you@example.com"`) |
| `PITRAG_TOKEN` | `pitrag serve --host` with anything other than `127.0.0.1`, `localhost` or `::1` |

A source enabled in `pitrag.yaml` whose secret is missing shows as `"degraded"` in `/health`, with
`off_reason` naming the variable: it holds the watermark back. The rest keep running.

`allowed` in `pitrag.yaml` lists the (source, provider) pairs cleared for retrieval, e.g. `[alpaca, benzinga]`,
`[sec, sec]`, and `[rss, <feed name>]` for an RSS wire (the feed name is its key under `sources`). With a
source enabled and `allowed` empty, `pitrag serve` and `pitrag ingest` exit 2 at once: nothing could ever be
retrieved.

- **Windows:** set user variables once with `setx APCA_API_KEY_ID "..."` (or through System Properties >
  Environment Variables). A scheduled task that runs as you picks them up at its next start.
- **Linux/macOS:** put `export` lines in a file only you can read (`chmod 600 ~/.pitrag.env`), and source it
  from the cron entry, as shown below.

## Files

Everything lives under `data_dir` from `pitrag.yaml`:

| Path | What |
|---|---|
| `live.duckdb` | the live index (only `serve`, `ingest` and `backfill --rebuild` write it) |
| `raw/` | the raw store (JSONL), the source of truth |
| `vectors/` | stored chunk vectors, reused by every rebuild |
| `research.duckdb`, `research_raw/` | the backfilled research index and its raw store |
| `cache.sqlite`, `ledger.jsonl` | the retrieval cache and the hash-chained ledger |
| `company_tickers.json`, `sic.json` | SEC reference files, downloaded on first use |
| `serve.lock` | holds the PID of the process writing the live index |

`serve.lock` uses an OS lock, so a second `pitrag serve` (or an `ingest` while a server runs) fails at once
with `index locked by PID <n>`. A lock file left by a crashed process does not block anything.

## Commands

```
pitrag serve   [--host 127.0.0.1] [--port 8765] [--filings research.duckdb] --config pitrag.yaml   # HTTP service + poller
pitrag ingest  --once | --every 10 --config pitrag.yaml                # poll without a server
pitrag backfill --source alpaca --from 2016-01-01 [--to 2026-11-30] --config pitrag.yaml
pitrag backfill --rebuild --config pitrag.yaml                         # live index again from raw/
pitrag embed   --config pitrag.yaml                                    # finish embedding research.duckdb
pitrag status  --config pitrag.yaml                                    # health while no server runs
pitrag verify  --config pitrag.yaml                                    # check the ledger chain
pitrag features --date today|YYYY-MM-DD [--from DATE] [--tickers A,B] [--sessions cal.txt]
               [--filings filings.duckdb] [--out f.parquet|f.csv] --config pitrag.yaml   # daily features
```

`pitrag serve` polls every source itself, every `min(poll_minutes)` minutes, on CPU. Do not schedule
`pitrag ingest` while a server runs: it is refused by the lock. Use `ingest --every` only on a machine that
does not run the server.

`backfill` and `embed` use the GPU if one is present; the live path never needs one. Run them by hand, when
the machine is otherwise idle. `--from` / `--to` take a date or a time with an explicit offset
(`2016-01-01`, `2016-01-01T09:30:00-05:00`); a date without an offset is UTC.

`backfill --source alpaca` walks the range one UTC calendar month at a time: each month is fetched and
committed as its own batch in `research_raw/`. If a month fails, the months before it are kept and the
command exits 1 naming the month to resume from (`--from YYYY-MM-01`); the research index is built when a
run completes, over everything `research_raw/` holds. `backfill --source sec` covers only each company's
`filings.recent` list in SEC's submissions file (about its last 1,000 filings), so older filings of very
active filers are not backfilled.

`backfill --rebuild` takes the lock, so stop the server first; the previous live index is kept as
`live.duckdb.bak`, together with its write-ahead log (`live.duckdb.bak.wal`) if a crash left one.

`serve --filings research.duckdb` gives retrieval its filing checks and `/features` its verification
counts; without it items say `"not_checked"` and those counts are null.

## Starting the server at logon

### Windows (Task Scheduler)

Create the task once from a terminal (adjust the paths; `pitrag` is on `PATH` after `pip install -e
"packages/pitrag[serve,embed]"`):

```bat
schtasks /Create /TN "pitrag serve" /SC ONLOGON /RL LIMITED /F ^
  /TR "cmd /c cd /d D:\pitrag && pitrag serve --config D:\pitrag\pitrag.yaml >> D:\pitrag-data\serve.log 2>&1"
```

- `/SC ONLOGON` starts it at each logon of the user who created it, with that user's environment variables.
- Start it now without logging off: `schtasks /Run /TN "pitrag serve"`.
- Stop it: `schtasks /End /TN "pitrag serve"`. Remove it: `schtasks /Delete /TN "pitrag serve" /F`.
- In Task Scheduler's UI, under Settings, untick "Stop the task if it runs longer than 3 days" so a server
  that runs for weeks is not killed.

### Linux/macOS (cron)

```cron
@reboot  . $HOME/.pitrag.env && cd $HOME/pitrag && pitrag serve --config pitrag.yaml >> $HOME/pitrag-data/serve.log 2>&1
```

`@reboot` runs when cron starts. To have it at login instead, start the same command from your login shell
profile or a `systemd --user` unit. A second start is harmless: it exits with `index locked by PID <n>`.

## Daily features at 17:15 New York

`pitrag features` writes one row per (session, ticker) for forecasting models, computed only from what was
available at that session's 17:00 New York cutoff (spec §5.6): `n_1d`, `n_5d`, `burst_z`, `filing_today`,
`days_since_earnings_filing`, `n_verified_5d`, `n_contradicted_5d`, `share_flagged_5d` and
`settings_version`. The default output is `data_dir/features/<date>.parquet`. Run it at 17:15 New York, after
the 17:00 cutoff and the next poll, on trading days:

```bat
schtasks /Create /TN "pitrag features" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 17:15 /RL LIMITED /F ^
  /TR "cmd /c cd /d D:\pitrag && pitrag features --date today --config D:\pitrag\pitrag.yaml >> D:\pitrag-data\features.log 2>&1"
```

`/ST` is the machine's local time: on a machine outside New York time, use the local time of 17:15 New York.

```cron
CRON_TZ=America/New_York
15 17 * * 1-5  . $HOME/.pitrag.env && cd $HOME/pitrag && pitrag features --date today --config pitrag.yaml >> $HOME/pitrag-data/features.log 2>&1
```

- **Calendar.** pitrag has no exchange calendar. Without `--sessions`, sessions are Monday-Friday business
  days, so an exchange holiday gets a row (and is counted as a session in the windows). Pass `--sessions`
  with one `YYYY-MM-DD` per line from your exchange calendar to avoid that; a date that is not in it exits 2.
- **History.** Each row needs the 64 sessions before it (63 for `burst_z`, plus one), which the command
  takes from the calendar; rows without that history hold NaN where a window is incomplete.
- **While the server runs** it holds the index, so the command asks `GET /features?date=...` on `--url`
  (default `http://127.0.0.1:8765`, with `PITRAG_TOKEN` as the bearer token if set). The server uses
  Monday-Friday business days and says so in its answer (`"calendar": "business-days"`).
- **Verification counts** need a research filings index (`--filings`, or `pitrag serve --filings`); without
  one `n_verified_5d` and `n_contradicted_5d` are NaN (null in `/features`, which also answers
  `"verification": "unavailable"`): nothing was checked, which is not the same as nothing checking out.
- **Final rows only.** A session whose 17:00 cutoff is after the live index's watermark is refused (the CLI
  exits 1, `/features` answers 422 "not final: cutoff after watermark"): its row could still change. Rows at
  or before the watermark never change as the live index grows. That holds for the live index only: rebuilding
  or extending the filings index (`--filings`) can change past rows' verification counts, `filing_today` and
  `days_since_earnings_filing`.
- **While the server runs**, `--filings` and `--sessions` are ignored (with a warning): the server uses its own.

## Checking health

```
curl -s http://127.0.0.1:8765/health
```

PowerShell: `Invoke-RestMethod http://127.0.0.1:8765/health | ConvertTo-Json -Depth 5`.

The response:

```json
{"status": "ok",
 "watermark": "2026-11-30T21:50:00+00:00",
 "watermark_lag_minutes": 4.2,
 "sources": {"alpaca": {"status": "ok", "last_success": "2026-11-30T21:50:00+00:00", "lag_minutes": 4.2,
                        "last_error": null, "warnings": []},
             "sec":    {"status": "degraded", "last_error": "sec: HTTP 503: request to https://data.sec.gov/... failed",
                        "...": "..."}},
 "counts": {"docs": 51234, "chunks": 98012, "vectors": 97440}}
```

- A source is `degraded` when its last poll failed, it has never fetched, or its lag is above
  `stale_after_polls × poll_minutes` (30 minutes by default). Then the whole status is `degraded`, and a
  consumer such as AEGIS should block news-dependent decisions.
- An enabled source whose secret is missing is also `degraded`, with `off_reason` naming the variable.
- `off` means disabled in `pitrag.yaml` (`off_reason`: "disabled in settings").
- `watermark_lag_minutes` is how far the watermark trails now; it grows while any enabled source fails.
- A failed scheduled poll is also written to the server's log (stderr, logger `pitrag`), secrets masked.
- `warnings` list items the last fetch skipped (for example one company's filing that failed); they are
  retried on the next poll.
- `watermark` is the moment up to which the index is complete. A `/retrieve` with a cutoff at or before it
  returns `"complete": true` and the same result forever.

With the server stopped, `pitrag status` prints the same report (without the last poll's errors) plus the
ledger check. `pitrag verify` (or `GET /ledger/verify`) recomputes the ledger's hash chain.

## Remote access

The default bind is `127.0.0.1`, with no authentication; it answers only requests whose `Host` header is
`127.0.0.1`, `localhost` or `::1` (any port), so a web page cannot reach it through DNS rebinding. To serve
other machines:

```
set PITRAG_TOKEN=<a long random string>        (PowerShell: $env:PITRAG_TOKEN = "...")
pitrag serve --host 0.0.0.0 --config pitrag.yaml
curl -s -H "Authorization: Bearer $PITRAG_TOKEN" http://server:8765/health
```

Without `PITRAG_TOKEN` a non-local bind exits at once. Every request without the right
`Authorization: Bearer` header gets 401. The token is never logged. Use a TLS-terminating proxy if the
traffic leaves a trusted network.
