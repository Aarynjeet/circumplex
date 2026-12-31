"""Supplementary CPU experiments. Frozen random and emotion-trained BiLSTMs share vocabulary."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from circumplex.config import load_config
from circumplex.data import EncodedDataset, clean_splits, load_goemotions, make_collate
from circumplex.evaluate import apply_thresholds, macro_f1, micro_f1
from circumplex.train import build_model, encode_texts, load_trained
from circumplex.transfer import transfer_data, tune_global_threshold
from circumplex.utils import set_seed


@torch.inference_mode()
def encode(net, tok, texts, length):
    data = EncodedDataset(encode_texts(tok, texts, length), np.zeros((len(texts), 1)))
    loader = DataLoader(data, batch_size=64, collate_fn=make_collate(0))
    return torch.cat([net.encode(b["input_ids"], b["attention_mask"]) for b in loader]).numpy()


def main():
    run = Path("runs/bilstm")
    trained, tok, cfg = load_trained(run, torch.device("cpu"))
    set_seed(cfg.seed)
    networks = {"random": build_model(cfg, tok).eval(), "emotion": trained}
    splits = clean_splits(load_goemotions("github"))
    with np.load(run / "predictions.npz") as predictions:
        for key in ("dev", "test"):
            split = splits[key]
            features = {
                k: encode(m, tok, split.texts, cfg.data.max_len) for k, m in networks.items()
            }
            probs = (
                torch.sigmoid(trained.head(torch.from_numpy(features["emotion"]))).detach().numpy()
            )
            np.testing.assert_allclose(probs, predictions[f"{key}_probs"], atol=1e-5)
            tmp = run / f"pooled_{key}.tmp.npz"
            np.savez_compressed(tmp, **features, ids=split.ids, y=split.y)
            tmp.replace(run / f"pooled_{key}.npz")

    transfer = load_config("configs/transfer.yaml")
    texts, Y, _, parts, stats = transfer_data(transfer)
    print(stats)
    vectors = {k: encode(m, tok, texts, transfer.data.max_len) for k, m in networks.items()}
    dev, test = parts["dev"], parts["test"]
    partial = run / "frozen_transfer.partial.csv"
    rows = pd.read_csv(partial).to_dict("records") if partial.exists() else []
    for seed in transfer.transfer["seeds"]:
        order = np.random.default_rng(seed).permutation(parts["train"])
        for frac in transfer.transfer["fractions"]:
            train = order[: round(frac * len(order))]
            for name, X in vectors.items():
                if any((r["init"], r["seed"], r["fraction"]) == (name, seed, frac) for r in rows):
                    continue
                clf = make_pipeline(
                    StandardScaler(),
                    OneVsRestClassifier(
                        LogisticRegression(solver="liblinear", max_iter=1000, random_state=seed)
                    ),
                )
                clf.fit(X[train], Y[train])
                thr = tune_global_threshold(Y[dev], clf.predict_proba(X[dev]))
                pred = apply_thresholds(clf.predict_proba(X[test]), thr)
                rows.append(
                    dict(
                        init=name,
                        fraction=frac,
                        seed=seed,
                        n_train=len(train),
                        n_test=len(test),
                        threshold=thr,
                        test_macro_f1=macro_f1(Y[test], pred),
                        test_micro_f1=micro_f1(Y[test], pred),
                    )
                )
                tmp = run / "frozen_transfer.tmp"
                pd.DataFrame(rows).to_csv(tmp, index=False)
                tmp.replace(partial)
    partial.replace(run / "frozen_transfer.csv")


if __name__ == "__main__":
    main()
