# pitrag

pitrag is a point-in-time retrieval library for financial news and filings. Every item carries the time it became available, and a query only ever sees items available at or before its as-of time, so backtests cannot leak the future.

```
pip install "git+https://github.com/AdityaRaj80/FinMARL#subdirectory=packages/pitrag"
```

Data rights: the Apache-2.0 license covers the package code only. It does not cover any news, filing or price data you ingest. That data stays under its provider's terms, and you must have the right to use it.
