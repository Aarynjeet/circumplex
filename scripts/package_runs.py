"""Build two private, portable archives from validated complete runs only."""

import argparse
import json
import zipfile
from pathlib import Path

from circumplex.analysis.report import find_runs, load_run
from circumplex.data import clean_splits, load_goemotions
from circumplex.kaggle import check_grid, check_revision
from circumplex.utils import git_commit_hash


def require_complete(runs):
    root = Path("runs")
    check_revision(root, git_commit_hash())
    expected = {
        "tfidf_lr",
        "bilstm",
        "abl_bilstm_maxpool",
        "abl_lora_r16_qkvo",
        "abl_roberta_pos_weight",
        "abl_roberta_focal",
    }
    expected.update(f"roberta_{kind}_s{seed}" for kind in ("full", "lora") for seed in (42, 43, 44))
    missing = expected - {run.name for run in runs}
    if missing:
        raise ValueError(f"Missing runs: {sorted(missing)}")
    check_grid(root / "transfer/results.csv")
    check_grid(root / "bilstm/frozen_transfer.csv", ("random", "emotion"))
    report = json.loads((root / "analysis/analysis.json").read_text())
    required = [
        "traces.txt",
        "transfer/config.yaml",
        "transfer/metrics.json",
        "analysis/leakage.json",
        "analysis/results_table.md",
        "tfidf_lr/model.joblib",
        "bilstm/best.pt",
        "bilstm/vocab.txt",
        "bilstm/pooled_dev.npz",
        "bilstm/pooled_test.npz",
    ]
    for kind in ("full", "lora"):
        required.extend(f"roberta_{kind}_s42/{f}" for f in ("best.pt", "tokenizer/tokenizer.json"))
    for variant in ("finetuned", "base", "random"):
        if variant not in report.get("rq3", {}):
            raise ValueError(f"Missing probe: {variant}")
        required.extend(f"roberta_full_s42/embeddings_{variant}_{s}.npz" for s in ("dev", "test"))
        required.extend(f"analysis/rq3_layers_{variant}_{pool}.csv" for pool in ("cls", "mean"))
    for name in required:
        if not (root / name).stat().st_size:
            raise ValueError(f"Empty artifact: {name}")


def package(output, strict=False):
    output.mkdir(exist_ok=True, parents=True)
    runs = find_runs("runs")
    if not runs:
        raise ValueError("No predictions to package")
    if strict:
        require_complete(runs)
    splits = clean_splits(load_goemotions("github"))
    with (
        zipfile.ZipFile(output / "circumplex_results.tmp", "w", zipfile.ZIP_DEFLATED) as results,
        zipfile.ZipFile(
            output / "circumplex_checkpoints.tmp", "w", zipfile.ZIP_DEFLATED
        ) as weights,
    ):
        if Path("runs/revision.txt").exists():
            for archive in (results, weights):
                archive.write("runs/revision.txt")
        for run in runs:
            load_run(run, splits)
            for f in run.glob("embeddings_*.npz"):
                results.write(f, compress_type=zipfile.ZIP_STORED)
            for name in (
                "metrics.json",
                "config.yaml",
                "curve.csv",
                "predictions.npz",
                "pooled_dev.npz",
                "pooled_test.npz",
            ):
                if (run / name).exists():
                    results.write(run / name)
            if (run / "best.pt").exists() or (run / "model.joblib").exists():
                for name in ("config.yaml", "metrics.json", "best.pt", "vocab.txt", "model.joblib"):
                    if (run / name).exists():
                        weights.write(run / name)
                for f in (run / "tokenizer").glob("*"):
                    if f.is_file():
                        weights.write(f)
        for f in (
            "analysis/analysis.json",
            "analysis/results_table.md",
            "analysis/leakage.json",
            "transfer/config.yaml",
            "transfer/metrics.json",
            "transfer/results.csv",
            "traces.txt",
            "tfidf_sweep.json",
            "original.json",
            "bilstm/frozen_transfer.csv",
        ):
            path = Path("runs") / f
            if path.exists():
                results.write(path)
        for f in Path("runs/analysis").glob("rq3_layers_*.csv"):
            results.write(f)
        for f in Path("runs/analysis").glob("progress_*.csv"):
            results.write(f)
        for f in Path("figures").glob("*.png"):
            results.write(f)
    for name in ("results", "checkpoints"):
        path = output / f"circumplex_{name}.zip"
        with zipfile.ZipFile(path.with_suffix(".tmp")) as z:
            if z.testzip() is not None:
                raise ValueError(f"Corrupt archive {path}")
        path.with_suffix(".tmp").replace(path)
        print(path, path.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    package(args.output, args.require_complete)
