"""Audit all cross-split collisions and validate the exact evaluation population."""

import argparse
import json
from itertools import combinations
from pathlib import Path

from circumplex.analysis.report import find_runs, load_run
from circumplex.data import clean_splits, load_goemotions, normalize
from circumplex.evaluate import macro_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/analysis/leakage.json"))
    args = parser.parse_args()
    original = load_goemotions("github")
    clean = clean_splits(original)
    result = {"sizes": {k: len(v) for k, v in clean.items()}, "runs": {}}
    for a, b in combinations(original, 2):
        left, right = original[a], original[b]
        seen = set(map(normalize, left.texts))
        overlap = set(map(normalize, clean[a].texts)).intersection(map(normalize, clean[b].texts))
        if overlap or set(clean[a].ids).intersection(clean[b].ids):
            raise ValueError(f"Leakage after cleaning {a}/{b}")
        result[f"{a}/{b}"] = {
            "clean_shared_texts": len(overlap),
            "ids": len(set(left.ids) & set(right.ids)),
            "exact_unique": len(set(left.texts) & set(right.texts)),
            "normalized_unique": len(seen.intersection(map(normalize, right.texts))),
            "affected_rows": sum(normalize(t) in seen for t in right.texts),
        }
    for run in find_runs(args.runs):
        r = load_run(run, clean)
        result["runs"][run.name] = macro_f1(r["test_y"], r["test_pred"])
    path = args.out
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(path.read_text())


if __name__ == "__main__":
    main()
