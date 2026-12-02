"""The companies a retriever knows: tickers, sectors and the names that mark a sentence as theirs."""
import hashlib
import json
import re
from dataclasses import astuple, dataclass


@dataclass(frozen=True)
class Entity:
    ticker: str
    name: str
    sector: str
    aliases: tuple[str, ...]
    cik: int | None = None
    former: tuple[str, ...] = ()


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

    @classmethod
    def from_mapping(cls, sectors: dict[str, list[str]], aliases: dict[str, str]) -> "Registry":
        """sectors: {sector: [tickers]}; aliases: {ticker: "name|other name"} (lower case, any order)."""
        out = []
        for sector, tickers in sectors.items():
            for t in tickers:
                names = tuple(aliases[t].split("|")) if t in aliases else ()
                out.append(Entity(t, names[0] if names else t, sector, names))
        return cls(out)

    @property
    def tickers(self) -> list[str]:
        return list(self._by)

    def get(self, symbol: str) -> Entity:
        if symbol not in self._by:
            raise ValueError(f"unknown ticker {symbol!r}")
        return self._by[symbol]

    def peers(self, ticker: str) -> list[str]:
        sector = self.get(ticker).sector
        return [t for t, e in self._by.items() if e.sector == sector and t != ticker]

    def pattern(self, ticker: str) -> re.Pattern:
        return name_pattern(ticker, self.get(ticker).aliases)

    def digest(self) -> str:
        rows = sorted(astuple(e) for e in self._by.values())
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()
