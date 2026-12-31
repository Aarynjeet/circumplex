"""Reproduce the historical C=1 score. Do not use these test results to select a model."""

import json
from pathlib import Path

import numpy as np

from circumplex.baselines import TfidfLogReg
from circumplex.config import load_config
from circumplex.data import load_goemotions, normalize
from circumplex.evaluate import full_report


def main():
    cfg = load_config("configs/tfidf_lr.yaml")
    splits = load_goemotions("github")
    train, dev, test = (splits[k] for k in ("train", "dev", "test"))
    model = TfidfLogReg({**cfg.baseline, "C": 1.0, "class_weight": None}, 42).fit(
        train.texts, train.y
    )
    d, t = model.predict_proba(dev.texts), model.predict_proba(test.texts)
    seen = set(map(normalize, train.texts))
    unique = np.array([normalize(x) not in seen for x in test.texts])
    results = {}
    for name, keep in (("original", np.ones(len(t), bool)), ("train_only_filter", unique)):
        report = full_report(dev.y, d, test.y[keep], t[keep], seed=42)
        results[name] = {
            "n": int(keep.sum()),
            "fixed": report["fixed_0.5"]["macro_f1"],
            "tuned": report["tuned"]["macro_f1_ci"],
            "micro": report["tuned"]["micro_f1"],
        }
    Path("runs/original.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    main()
