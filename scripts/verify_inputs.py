"""Verify all raw FNSPID source bytes against their original SHA256 values and restore the current manifest."""

import json

from build_fnspid_subset import NEWS_FILES, OUT, PRICE_ZIP, ROOT, sha256


def main():
    current_path = OUT / "build_manifest.json"
    current = json.loads(current_path.read_text()) if current_path.exists() else None
    reference = json.loads((ROOT / "reports/reproducibility/source_hashes.json").read_text())
    entries = {}
    for path in [*NEWS_FILES.values(), PRICE_ZIP]:
        original = next(row for name, row in reference.items() if name.endswith(path.name))
        digest = sha256(path)
        if digest != original["sha256"] or path.stat().st_size != original["bytes"]:
            raise ValueError(f"Source content differs from the original snapshot: {path.name}")
        entries[path.relative_to(ROOT).as_posix()] = dict(bytes=path.stat().st_size, sha256=digest)
        print(f"Verified {path.name}", flush=True)
    if current is not None:
        current["sources"] = entries
        current_path.write_text(json.dumps(current, indent=2))
    destination = ROOT / "reports/reproducibility"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "source_hashes.json").write_text(json.dumps(entries, indent=2))


if __name__ == "__main__":
    main()
