import json
from pathlib import Path

from aegis.data import universe
from aegis.retrieval.search import ALIASES

SNAP = Path(__file__).parents[1] / "packages/pitrag/tests/fixtures/aegis_universe_snapshot.json"


def test_snapshot_matches_live_aegis():
    snap = json.loads(SNAP.read_text())
    assert snap["universe"] == universe()["universe"]
    assert snap["aliases"] == ALIASES
