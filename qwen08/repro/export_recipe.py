"""Reconstruct private recipes from an existing labelled frame cache.

This only reads an already labelled cache. Keep the output local; it is not a
public fixture. It cannot recover missing hand labels or private comparison
results from the MKVs alone.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def index(row):
    return row["clip"], row["tick"]


def rows_from_cache(cache, split):
    p = cache / split
    doc = json.loads((p / "metadata.json").read_text())
    windows = doc["windows"]
    frames = np.load(p / "stacked.npy", mmap_mode="r", allow_pickle=False)
    assert frames.ndim == 5 and frames.shape[0] == len(windows) and frames.shape[1] >= 1
    assert frames.shape[2:] == (384, 256, 3) and frames.dtype == np.uint8
    assert [x["index"] for x in windows] == list(range(len(windows)))
    assert len({index(x) for x in windows}) == len(windows)
    return [
        dict(row, sha256=hashlib.sha256(frames[i, -1, 192:].tobytes()).hexdigest())
        for i, row in enumerate(windows)
    ]


def prior_rows(previous, split, rows):
    key = {"real": "primary_fixed", "fresh": "fresh_fixed"}[split]
    details = previous[key]["refined_plus_guard"]["details"]
    assert list(map(index, details)) == list(map(index, rows))
    return [[x["foot"] for x in d["candidates"]] for d in details]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_cache", type=Path)
    p.add_argument("recipe_dir", type=Path, help="new non-public output directory")
    p.add_argument("--event-names", type=Path,
                   help="default: evt-names.json in source_cache")
    p.add_argument("--prior-results", type=Path,
                   help="optional existing private results for the baseline-comparison recipe")
    a = p.parse_args()
    event_names = a.event_names or a.source_cache / "evt-names.json"
    result = {"evt-names": json.loads(event_names.read_text())}
    previous = json.loads(a.prior_results.read_text()) if a.prior_results else None
    for split in ("dev", "real", "events", "fresh"):
        rows = rows_from_cache(a.source_cache, split)
        result[split] = {"windows": rows}
        if previous is not None and split in ("real", "fresh"):
            result[f"prior_{split}"] = prior_rows(previous, split, rows)
    a.recipe_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    for key, doc in result.items():
        path = a.recipe_dir / f"{key}.json"
        with path.open("x") as out:
            json.dump(doc, out, indent=2, ensure_ascii=False)
            out.write("\n")
        path.chmod(0o600)
    print(f"Private recipe files generated: {len(result)}")


if __name__ == "__main__":
    main()
