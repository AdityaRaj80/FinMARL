"""Poll Alpaca news and SEC filings into data/live/ (see aegis.ingest). Needs the keys in the environment.

  python scripts/run_live.py --once          # one pass, print what was added
  python scripts/run_live.py --every 10      # poll every 10 minutes until stopped
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aegis.ingest import poll_once  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--once", action="store_true")
ap.add_argument("--every", type=float, default=10.0, help="minutes between polls (5-15 per the plan)")
args = ap.parse_args()
while True:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), json.dumps(poll_once()), flush=True)
    if args.once:
        break
    time.sleep(args.every * 60)
