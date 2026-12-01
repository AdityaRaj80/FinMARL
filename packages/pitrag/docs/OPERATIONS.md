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

A source whose secret is missing shows as `"off"` in `/health`, and the rest keep running.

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
pitrag serve   [--host 127.0.0.1] [--port 8765] --config pitrag.yaml   # HTTP service + poller
pitrag ingest  --once | --every 10 --config pitrag.yaml                # poll without a server
pitrag backfill --source alpaca --from 2016-01-01 [--to 2026-11-30] --config pitrag.yaml
pitrag backfill --rebuild --config pitrag.yaml                         # live index again from raw/
pitrag embed   --config pitrag.yaml                                    # finish embedding research.duckdb
pitrag status  --config pitrag.yaml                                    # health while no server runs
pitrag verify  --config pitrag.yaml                                    # check the ledger chain
```

`pitrag serve` polls every source itself, every `min(poll_minutes)` minutes, on CPU. Do not schedule
`pitrag ingest` while a server runs: it is refused by the lock. Use `ingest --every` only on a machine that
does not run the server.

`backfill` and `embed` use the GPU if one is present; the live path never needs one. Run them by hand, when
the machine is otherwise idle. `backfill --rebuild` takes the lock, so stop the server first; the previous
live index is kept as `live.duckdb.bak`.

## Starting the server at logon

### Windows (Task Scheduler)

Create the task once from a terminal (adjust the paths; `pitrag` is on `PATH` after `pip install -e
packages/pitrag[serve]`):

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

## Checking health

```
curl -s http://127.0.0.1:8765/health
```

PowerShell: `Invoke-RestMethod http://127.0.0.1:8765/health | ConvertTo-Json -Depth 5`.

The response:

```json
{"status": "ok",
 "watermark": "2026-11-30T21:50:00+00:00",
 "sources": {"alpaca": {"status": "ok", "last_success": "2026-11-30T21:50:00+00:00", "lag_minutes": 4.2,
                        "last_error": null, "warnings": []},
             "sec":    {"status": "degraded", "last_error": "sec: HTTP 503: request to https://data.sec.gov/... failed",
                        "...": "..."}},
 "counts": {"docs": 51234, "chunks": 98012, "vectors": 97440}}
```

- A source is `degraded` when its last poll failed, it has never fetched, or its lag is above
  `stale_after_polls × poll_minutes` (30 minutes by default). Then the whole status is `degraded`, and a
  consumer such as AEGIS should block news-dependent decisions.
- `off` means disabled in `pitrag.yaml` or a secret is missing (`off_reason` says which variable).
- `warnings` list items the last fetch skipped (for example one company's filing that failed); they are
  retried on the next poll.
- `watermark` is the moment up to which the index is complete. A `/retrieve` with a cutoff at or before it
  returns `"complete": true` and the same result forever.

With the server stopped, `pitrag status` prints the same report (without the last poll's errors) plus the
ledger check. `pitrag verify` (or `GET /ledger/verify`) recomputes the ledger's hash chain.

## Remote access

The default bind is `127.0.0.1`, with no authentication. To serve other machines:

```
set PITRAG_TOKEN=<a long random string>        (PowerShell: $env:PITRAG_TOKEN = "...")
pitrag serve --host 0.0.0.0 --config pitrag.yaml
curl -s -H "Authorization: Bearer $PITRAG_TOKEN" http://server:8765/health
```

Without `PITRAG_TOKEN` a non-local bind exits at once. Every request without the right
`Authorization: Bearer` header gets 401. The token is never logged. Use a TLS-terminating proxy if the
traffic leaves a trusted network.
