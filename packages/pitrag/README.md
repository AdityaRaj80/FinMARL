# pitrag

pitrag is a point-in-time retrieval library for financial news and filings. Every item carries the time it
became available, and a query only ever sees items available at or before its as-of time, so backtests
cannot leak the future.

## Install

```
pip install "pitrag[serve,embed] @ git+https://github.com/AdityaRaj80/FinMARL#subdirectory=packages/pitrag"
```

`serve` adds the HTTP service (FastAPI, uvicorn); `embed` adds the embedding model (sentence-transformers,
torch). The library alone (`pip install "git+...#subdirectory=packages/pitrag"`) can query an existing index
with an embedder you pass in.

## Configure

A minimal `pitrag.yaml` (a fuller one is in [examples/pitrag.yaml](examples/pitrag.yaml)):

```yaml
data_dir: ./pitrag-data
universe: [AAPL, MSFT, {ticker: META, former: [FB]}]
sources:
  alpaca: {enabled: true, licence: "non-commercial research", poll_minutes: 10}
  sec:    {enabled: true, licence: "public domain (SEC)", poll_minutes: 10}
allowed:              # the (source, provider) pairs cleared for retrieval; empty: serve/ingest refuse to start
  - [alpaca, benzinga]
  - [sec, sec]
  # an RSS wire configured as `rss_globenewswire: {enabled: true, url: ...}` is allowed as
  # [rss, rss_globenewswire], i.e. [rss, <feed name>]
```

Secrets come only from the environment, never from the file:

```
export APCA_API_KEY_ID=...  APCA_API_SECRET_KEY=...      # alpaca news
export SEC_USER_AGENT="Your Name you@example.com"         # sec filings, and SEC's ticker file on first run
```

(PowerShell: `$env:APCA_API_KEY_ID = "..."`, or `setx` to keep them.)

## Run the service

```
pitrag serve --config pitrag.yaml          # binds 127.0.0.1:8765 and polls every source in the background
```

Retrieve with a cutoff that has an explicit UTC offset (a naive time is refused):

```
curl -s -X POST http://127.0.0.1:8765/retrieve -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "cutoff": "2026-11-30T17:00:00-05:00", "view": "event",
       "query": "Apple quarterly results EPS revenue", "k": 5}'
```

The answer is `{"items": [...], "complete": true|false}`; `complete` is true when the cutoff is at or
before the index watermark, and then the same request returns the same items forever. Views: `company`,
`event`, `market`, `analog`.

```
curl -s http://127.0.0.1:8765/health
```

reports each source's status, last success and lag, the `watermark`, `watermark_lag_minutes` and index
counts. A `degraded` status means the index is falling behind: block decisions that need fresh news.

Daily point-in-time features per ticker (only for sessions whose 17:00 New York cutoff is at or before the
watermark):

```
curl -s "http://127.0.0.1:8765/features?date=2026-11-27&tickers=AAPL,MSFT"
```

`n_verified_5d` and `n_contradicted_5d` need a filings index (`pitrag serve --filings research.duckdb`);
without one they are null and the answer says `"verification": "unavailable"`.

## Use it as a library

```python
from pitrag import Registry, Retriever, load_settings
from pitrag.cli import load_registry

settings = load_settings("pitrag.yaml")
registry = load_registry(settings)  # from SEC's ticker file, cached in data_dir
# or, offline: Registry.from_mapping({"Tech": ["AAPL", "MSFT"]}, {"AAPL": "apple", "MSFT": "microsoft"})
r = Retriever(settings.data_dir / "research.duckdb", settings.data_dir / "my-cache.sqlite", None, registry,
              allowed=settings.allowed)
out = r.search("AAPL", "2022-01-27T22:00:00Z", "event", "Apple quarterly results EPS revenue", k=5)
for item in out["items"]:
    print(item["available_at"], item["headline"], item["confidence"])
```

While a server runs it holds `live.duckdb`; query the server over HTTP, or point the library at a research
index built with `pitrag backfill`.

## More

[docs/OPERATIONS.md](docs/OPERATIONS.md) covers every command (`ingest`, `backfill`, `embed`, `status`,
`verify`, `features`), starting the server at logon, health and remote access with `PITRAG_TOKEN`.

**Data rights.** The Apache-2.0 license covers the package code only. It does not cover any news, filing
or price data you ingest. That data stays under its provider's terms, and you must have the right to use it;
`allowed` is where you record which (source, provider) pairs you have cleared.
