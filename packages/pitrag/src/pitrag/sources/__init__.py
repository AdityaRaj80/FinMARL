"""Source adapters (spec §5.4): each turns one upstream feed into Records for the raw store."""
from .alpaca import AlpacaNews
from .base import Source, SourceError
from .rss import RssWire
from .sec import SecFilings

__all__ = ["AlpacaNews", "RssWire", "SecFilings", "Source", "SourceError"]
