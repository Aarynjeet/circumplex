import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from circumplex.analysis import probing
from circumplex.kaggle import check_grid, restore_runs
from scripts import build_notebooks, package_runs


def test_probe_resumes_only_on_identical_features(tmp_path, monkeypatch):
    features = np.ones((2, 8, 4))
    labels = np.eye(28)[:8]
    path = tmp_path / "layers.csv"
    args = features, labels, features, labels, np.ones((27, 2)), path
    calls = []

    def score(*_):
        calls.append(1)
        return {"valence_r2": 0.1, "arousal_r2": 0.2, "alpha": 1}

    monkeypatch.setattr(probing, "ridge_probe", score)
    expected = probing.layerwise_probe(*args)
    pd.testing.assert_frame_equal(probing.layerwise_probe(*args), expected)
    assert len(calls) == 2
    features[0, 0, 0] = 10
    with pytest.raises(ValueError):
        probing.layerwise_probe(*args)


def test_private_restart(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("runs")
    restore_runs(root, "abc")
    run = root / "model"
    run.mkdir()
    (run / "config.yaml").write_text("_meta: {git_commit: abc}")
    for name in (
        "metrics.json",
        "predictions.npz",
        "best.pt",
        "embeddings_base_dev.npz",
        "errors.jsonl",
        "resume.pt",
        "thinking_traps.jsonl",
        "emotion_vad.csv",
    ):
        (run / name).write_text(name)
    staged = tmp_path / "stage/runs"
    restore_runs(staged, "abc", tmp_path)
    assert (staged / "model/resume.pt").read_text() == "resume.pt"
    (staged / "model/resume.pt").write_text("newer")
    restore_runs(staged, "abc", tmp_path)
    assert (staged / "model/resume.pt").read_text() == "newer"
    with pytest.raises(ValueError):
        restore_runs(tmp_path / "bad/runs", "other", tmp_path)
    assert not (tmp_path / "bad/runs").exists()
    monkeypatch.setattr(package_runs, "load_goemotions", lambda _: {})
    monkeypatch.setattr(package_runs, "clean_splits", lambda x: x)
    monkeypatch.setattr(package_runs, "load_run", lambda *_: None)
    package_runs.package(Path("archives"))
    restored = tmp_path / "fresh/runs"
    restore_runs(restored, "abc", Path("archives"))
    assert {p.name for p in (restored / "model").iterdir()} == {
        "metrics.json",
        "predictions.npz",
        "best.pt",
        "embeddings_base_dev.npz",
        "config.yaml",
    }
    with pytest.raises(ValueError):
        restore_runs(tmp_path / "mismatch/runs", "other", Path("archives"))


def test_grid_requires_all_24_distinct_combinations(tmp_path):
    path = tmp_path / "results.csv"
    rows = list(product(["vanilla", "emotion"], [0.1, 0.25, 0.5, 1.0], range(3)))
    df = pd.DataFrame(rows, columns=["init", "fraction", "seed"])
    df["test_macro_f1"] = df["test_micro_f1"] = df["threshold"] = 0.5
    df.to_csv(path, index=False)
    check_grid(path)
    df.iloc[-1] = df.iloc[0]
    df.to_csv(path, index=False)
    with pytest.raises(ValueError):
        check_grid(path)


def test_training_notebook_matches_source():
    nb = json.loads(Path("notebooks/train_kaggle.ipynb").read_text(encoding="utf8"))
    assert nb == build_notebooks.notebook(build_notebooks.TRAIN)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
