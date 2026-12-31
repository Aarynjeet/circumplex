"""Restore private Kaggle outputs into an empty workspace, never over live runs."""

import shutil
import tempfile
import zipfile
from itertools import product
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import yaml

from circumplex.analysis.report import load_run
from circumplex.config import config_from_dict


def restore_runs(output: Path, revision: str, source: Path | None = None):
    """Prefer existing local progress. Publish an imported directory only after validation."""
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as stage:
            target = Path(stage) / "runs"
            if source is None:
                target.mkdir()
                (target / "revision.txt").write_text(revision)
            elif (source / "runs").is_dir():
                shutil.copytree(source / "runs", target, copy_function=shutil.copyfile)
            else:
                for kind in ("results", "checkpoints"):
                    with zipfile.ZipFile(source / f"circumplex_{kind}.zip") as archive:
                        if archive.read("runs/revision.txt").decode().strip() != revision:
                            raise ValueError("Archive revision mismatch")
                        for name in archive.namelist():
                            if not name.startswith("runs/") or name.endswith("/"):
                                continue
                            if ".." in PurePosixPath(name).parts or "\\" in name or ":" in name:
                                raise ValueError("Invalid archive path")
                            path = Path(stage) / name
                            if path.exists():
                                if path.read_bytes() != archive.read(name):
                                    raise ValueError(f"Conflicting archives at {name}")
                                continue
                            archive.extract(name, stage)
            check_revision(target, revision)
            target.rename(output)
    check_revision(output, revision)


def check_revision(output: Path, revision: str):
    if (output / "revision.txt").read_text().strip() != revision:
        raise ValueError("Resume with the original Git revision or an empty workspace")
    for path in output.glob("*/config.yaml"):
        if yaml.safe_load(path.read_text())["_meta"]["git_commit"] != revision:
            raise ValueError(f"Different code revision in {path}")


def completed(run: Path, cfg, splits):
    if not (run / "metrics.json").exists():
        return False
    saved = config_from_dict(yaml.safe_load((run / "config.yaml").read_text()))
    if saved != cfg:
        raise ValueError(f"Configuration changed for {run}")
    files = ["predictions.npz"]
    if cfg.model.type != "tfidf_lr":
        files.append("curve.csv")
    if cfg.output.save_checkpoint:
        files += {
            "tfidf_lr": ["model.joblib"],
            "bilstm": ["best.pt", "vocab.txt"],
            "transformer": ["best.pt", "tokenizer/tokenizer.json"],
        }[cfg.model.type]
    for name in files:
        path = run / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Incomplete output {path}. Restore the full private output.")
    load_run(run, splits)
    return True


def check_grid(path, inits=("vanilla", "emotion")):
    frame = pd.read_csv(path)
    expected = set(product(inits, (0.1, 0.25, 0.5, 1.0), range(3)))
    keys = frame[["init", "fraction", "seed"]].itertuples(index=False, name=None)
    scores = frame[["test_macro_f1", "test_micro_f1", "threshold"]].to_numpy()
    if (
        len(frame) != len(expected)
        or set(keys) != expected
        or not np.isfinite(scores).all()
        or not ((scores >= 0) & (scores <= 1)).all()
    ):
        raise ValueError(f"Invalid or incomplete transfer grid in {path}")
