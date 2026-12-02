"""The companies a retriever knows: tickers, sectors and the names that mark a sentence as theirs."""
import hashlib
import json
import os
import re
import time
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Iterable

from .config import secret

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_SPACING = 0.1  # SEC allows 10 requests a second


@dataclass(frozen=True)
class Entity:
    ticker: str
    name: str
    sector: str
    aliases: tuple[str, ...]
    cik: int | None = None
    former: tuple[str, ...] = ()


def normalise(symbol: str) -> str:
    """Upper-case; "." and "/" become "-" (BRK.B, brk/b -> BRK-B)."""
    return symbol.strip().upper().replace(".", "-").replace("/", "-")


_SUFFIX = re.compile(
    r"(?:^|[\s,])(?:inc|corp|corporation|co|company|holdings|group|plc|ltd|class [a-c]|/de/|/ny/)[\s.,]*$")


def derive_aliases(name: str) -> tuple[str, ...]:
    """Lower-case issuer name without "the" or corporate suffixes; empty if under 3 characters."""
    n = re.sub(r"^the\s+", "", name.lower().strip())
    while True:
        m = re.sub(r"[\s.,]+$", "", n)
        m = _SUFFIX.sub("", m)
        if m == n:
            break
        n = m
    n = n.strip()
    return (n,) if len(n) >= 3 else ()


def name_pattern(ticker: str, aliases: tuple[str, ...] = ()) -> re.Pattern:
    """Issuer aliases (any case) or the ticker (exact case). A one-letter ticker ("C") counts only as
    "NYSE: C" or "$C", since a bare letter is too common ("Series C"). No aliases: the lower-case ticker."""
    t = re.escape(ticker)
    sym = rf"(?:(?:NYSE|NASDAQ|Nasdaq):\s*|\$){t}\b" if len(ticker) == 1 else rf"\b{t}\b"
    names = "|".join(re.escape(a) for a in aliases) or re.escape(ticker.lower())
    return re.compile(rf"(?i:\b(?:{names})\b)|{sym}")


class Registry:
    def __init__(self, entities):
        self._by = {e.ticker: e for e in entities}
        self._former = {normalise(f): e.ticker for e in self._by.values() for f in e.former}

    @classmethod
    def from_mapping(cls, sectors: dict[str, list[str]], aliases: dict[str, str]) -> "Registry":
        """sectors: {sector: [tickers]}; aliases: {ticker: "name|other name"} (lower case, any order)."""
        out = []
        for sector, tickers in sectors.items():
            for t in tickers:
                names = tuple(aliases[t].split("|")) if t in aliases else ()
                out.append(Entity(t, names[0] if names else t, sector, names))
        return cls(out)

    @classmethod
    def from_sec(cls, universe: Iterable[str | dict], company_tickers: Path, sic: dict[str, str],
                 overrides: dict | None = None) -> "Registry":
        """universe: tickers or {"ticker": ...} dicts. overrides: {ticker: {"aliases", "former", "sector"}}.
        Sector defaults to "SIC" + the first two SIC digits; an override's sector wins."""
        rows = {}
        for r in json.loads(Path(company_tickers).read_text()).values():
            rows.setdefault(normalise(r["ticker"]), r)
        sic = {normalise(k): v for k, v in sic.items()}
        ov = {normalise(k): v for k, v in (overrides or {}).items()}
        out = []
        for u in universe:
            t = normalise(u["ticker"] if isinstance(u, dict) else u)
            if t not in rows:
                raise ValueError(f"unknown ticker {t!r}")
            o = ov.get(t, {})
            r = rows[t]
            sector = o.get("sector") or (f"SIC{sic[t][:2]}" if t in sic else None)
            if sector is None:
                raise ValueError(f"no SIC code for {t!r}")
            aliases = tuple(o["aliases"]) if "aliases" in o else derive_aliases(r["title"])
            out.append(Entity(t, r["title"], sector, aliases, int(r["cik_str"]), tuple(o.get("former", ()))))
        return cls(out)

    @property
    def tickers(self) -> list[str]:
        return list(self._by)

    def get(self, symbol: str) -> Entity:
        if symbol in self._by:
            return self._by[symbol]
        n = normalise(symbol)
        n = self._former.get(n, n)
        if n not in self._by:
            raise ValueError(f"unknown ticker {symbol!r}")
        return self._by[n]

    def peers(self, ticker: str) -> list[str]:
        me = self.get(ticker)
        return [t for t, e in self._by.items() if e.sector == me.sector and t != me.ticker]

    def pattern(self, ticker: str) -> re.Pattern:
        e = self.get(ticker)
        return name_pattern(e.ticker, e.aliases)

    def digest(self) -> str:
        rows = sorted(astuple(e) for e in self._by.values())
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _headers() -> dict:
    return {"User-Agent": secret("SEC_USER_AGENT")}


def fetch_company_tickers(client, dest: Path, sleep=time.sleep) -> None:
    """Download the SEC ticker file to dest."""
    h = _headers()
    r = client.get(COMPANY_TICKERS_URL, headers=h)
    r.raise_for_status()
    json.loads(r.content)  # an HTML error page must not replace the file
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        tmp.write_bytes(r.content)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    sleep(SEC_SPACING)


def fetch_sic(client, ciks: dict[str, int], sleep=time.sleep) -> dict[str, str]:
    """{ticker: sic} from each company's submissions file, one request per 0.1 s."""
    h = _headers()
    out = {}
    for ticker, cik in ciks.items():
        r = client.get(SUBMISSIONS_URL.format(cik=int(cik)), headers=h)
        r.raise_for_status()
        sic = r.json().get("sic")
        if sic:
            out[ticker] = str(sic)
        sleep(SEC_SPACING)
    return out
