import json

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from circumplex.analysis.confusion import mantel_test
from circumplex.analysis.report import load_run
from circumplex.baselines import TfidfLogReg
from circumplex.config import TrainConfig
from circumplex.data import EncodedDataset, Split, clean_splits, make_collate
from circumplex.evaluate import full_report
from circumplex.labels import EMOTIONS
from circumplex.models.bilstm import BiLSTMClassifier
from circumplex.train import fit


def test_trace_prints_every_score_even_when_only_15_selected(capsys):
    from scripts.trace_example import _finish

    logits = torch.tensor([[1.0] * 15 + [-1.0] * 13])
    _finish(logits, np.full(28, 0.5))
    output = capsys.readouterr().out
    rows = [line.split()[0] for line in output.splitlines() if " selected " in line]
    assert rows == list(EMOTIONS)
    assert "15 of 28 labels" in output


def test_forward_filter():
    def part(prefix, texts):
        return Split(
            texts, [[i] for i in range(len(texts))], [prefix + str(i) for i in range(len(texts))]
        )

    raw = {
        "train": part("a", ["Foo bar"]),
        "dev": part("b", ["FOO  BAR", "other"]),
        "test": part("c", [" other ", "foo bar", "safe"]),
    }
    filtered = clean_splits(raw)
    assert filtered["train"] == raw["train"]
    assert filtered["dev"].ids == ["b1"]
    assert filtered["test"].label_ids == [[2]]
    raw["test"].ids[0] = "a0"
    with pytest.raises(ValueError):
        clean_splits(raw)


def test_frozen_features():
    model = TfidfLogReg({"min_df": 1, "char_ngrams": [2, 3]})
    model._features(["first", "second"], fit=True)
    before = [v.idf_.copy() for v in (model.word, model.char)]
    model._features(["zzzzz unseen"])
    for v, idf in zip((model.word, model.char), before, strict=True):
        assert "zz" not in v.vocabulary_ and "unseen" not in v.vocabulary_
        np.testing.assert_array_equal(v.idf_, idf)


def test_audit_reorders_thresholds_and_rejects_stale_ids(tmp_path):
    split = Split(["one", "two"], [[0], [1]], ["a", "b"])
    y = split.y
    scores = y * 0.7
    scores[1, 0] = 0.4
    report = full_report(y, scores, y, scores, n_boot=10)
    report["thresholds"] = dict(reversed(report["thresholds"].items()))
    (tmp_path / "metrics.json").write_text(json.dumps(report))
    np.savez(
        tmp_path / "predictions.npz",
        dev_probs=scores,
        test_probs=scores,
        dev_y=y,
        test_y=y,
        dev_ids=split.ids,
        test_ids=split.ids,
    )
    assert len(report["thresholds"]) == len(EMOTIONS) == 28
    np.testing.assert_array_equal(load_run(tmp_path)["test_pred"], y)
    split.ids.reverse()
    with pytest.raises(ValueError, match="stale"):
        load_run(tmp_path, {"dev": split, "test": split})


def test_invalid_statistics():
    with pytest.raises(ValueError):
        mantel_test(np.zeros((3, 3)), np.eye(3))
    y = np.zeros((3, 28))
    with pytest.raises(ValueError):
        full_report(y, y, y, y[:, :15])
    with pytest.raises(ValueError):
        full_report(y, y, y, y + np.nan)


def test_resume_after_epoch(tmp_path, monkeypatch):
    data = EncodedDataset([[2, 3]] * 7, np.eye(28, dtype=np.float32)[:7])
    cfg = TrainConfig(epochs=3, lr=0.01, grad_accum_steps=2)

    def train(path):
        torch.manual_seed(42)
        model = BiLSTMClassifier(8, emb_dim=4, hidden_dim=4)
        loader = DataLoader(
            data,
            batch_size=3,
            shuffle=True,
            collate_fn=make_collate(0),
            generator=torch.Generator().manual_seed(42),
        )
        result = fit(
            model,
            loader,
            loader,
            nn.BCEWithLogitsLoss(),
            cfg,
            torch.device("cpu"),
            resume_path=path,
        )
        return result, model

    original, expected = train(None)
    path = tmp_path / "resume.pt"
    replace = type(path).replace

    def interrupt(self, dest):
        replace(self, dest)
        raise InterruptedError

    with monkeypatch.context() as m:
        m.setattr(type(path), "replace", interrupt)
        with pytest.raises(InterruptedError):
            train(path)
    resumed, actual = train(path)
    assert resumed.history == original.history
    for a, b in zip(expected.parameters(), actual.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_demo_28_and_mixed(tmp_path, monkeypatch):
    gr = pytest.importorskip("gradio")
    from demo import app

    monkeypatch.setattr(app, "available", lambda: {"fixture": tmp_path})
    monkeypatch.setattr(app, "load", lambda _: (None, None, None, np.full(28, 0.5)))
    monkeypatch.setattr(app, "predict", lambda *_: np.array([0.8, 0.6] + [0.1] * 26))
    summary, fig, rows, _ = app.analyse("Example", "fixture")
    assert len(rows) == 28 and "Mixed" in summary and len(fig.axes) == 1
    assert set(app.POSITIONS) == set(EMOTIONS[:-1])
    for invalid in ("  ", "x" * 1001):
        with pytest.raises(gr.Error):
            app.analyse(invalid, "fixture")
    assert app.build_demo()
