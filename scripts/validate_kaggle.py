"""Audit a private pair of extracted results and checkpoints from the Phase 1 notebook."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from circumplex.analysis import probing, report
from circumplex.config import config_from_dict, load_config
from circumplex.data import clean_splits, load_goemotions, normalize
from circumplex.evaluate import full_report
from circumplex.kaggle import check_grid, check_revision, completed
from circumplex.transfer import transfer_data
from circumplex.vad import load_emotion_vad, va_matrix

REVISION = "03e153c421be44d4a22749f6072749b94dbba5aa"


def compare(actual, expected):
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(actual[key], value)
    elif isinstance(expected, (float, int)):
        np.testing.assert_allclose(actual, expected, atol=1e-7)
    elif actual != expected:
        raise ValueError(f"Unexpected value {actual} (expected {expected})")


def validate(root, regenerated):
    check_revision(root, REVISION)
    splits = clean_splits(load_goemotions("github"))
    seen = set()
    for key, n in zip(("train", "dev", "test"), (43410, 5377, 5379), strict=True):
        texts = set(map(normalize, splits[key].texts))
        if seen & texts or len(splits[key]) != n:
            raise ValueError(key)
        seen.update(texts)
    configs = {"bilstm": "bilstm", "tfidf_lr": "tfidf_lr"}
    configs.update(
        {
            f"roberta_{kind}_s{seed}": f"transformer_{kind}"
            for kind in ("full", "lora")
            for seed in (42, 43, 44)
        }
    )
    for name in ("roberta_pos_weight", "roberta_focal", "bilstm_maxpool", "lora_r16"):
        configs["abl_" + name + ("_qkvo" if name == "lora_r16" else "")] = "ablations/" + name
    if {p.name for p in report.find_runs(root)} != set(configs):
        raise ValueError("Missing or unexpected run directories")
    for name, source in configs.items():
        path = root / name
        seed = int(name[-2:]) if name.startswith("roberta_") else 42
        extra = ["output.save_checkpoint=false"] if seed != 42 or name.startswith("abl_") else []
        cfg = load_config(f"configs/{source}.yaml", [f"name={name}", f"seed={seed}", *extra])
        if not completed(path, cfg, splits):
            raise ValueError(name)
        m = json.loads((path / "metrics.json").read_text())
        compare(m, {"run": name, "model_type": cfg.model.type})
        with np.load(path / "predictions.npz") as p:
            compare(
                m, full_report(p["dev_y"], p["dev_probs"], p["test_y"], p["test_probs"], 1000, seed)
            )
        if name != "tfidf_lr":
            curve = pd.read_csv(path / "curve.csv")
            best = curve.loc[curve.dev_macro_f1_tuned.idxmax()]
            compare(
                m,
                {
                    "best_step": int(best.step),
                    "best_dev_macro_f1_tuned": float(best.dev_macro_f1_tuned),
                    "optimizer_steps": int(curve.step.iloc[-1]),
                },
            )
        print("Verified", name, flush=True)
    cfg = load_config("configs/transfer.yaml")
    if config_from_dict(yaml.safe_load((root / "transfer/config.yaml").read_text())) != cfg:
        raise ValueError("Transfer config")
    *_, parts, stats = transfer_data(cfg)
    metrics = json.loads((root / "transfer/metrics.json").read_text())
    compare(metrics["dataset"], stats)
    for file, inits in [
        ("transfer/results.csv", ("vanilla", "emotion")),
        ("bilstm/frozen_transfer.csv", ("random", "emotion")),
    ]:
        check_grid(root / file, inits)
        frame = pd.read_csv(root / file)
        np.testing.assert_array_equal(frame.n_train, (frame.fraction * len(parts["train"])).round())
        if "n_test" in frame:
            np.testing.assert_equal(frame.n_test.to_numpy(), len(parts["test"]))
        else:
            summary = (
                frame.groupby(["init", "fraction"])["test_macro_f1"]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            pd.testing.assert_frame_equal(pd.DataFrame(metrics["summary"]), summary)
    print("Verified transfer grids and summary")
    va = va_matrix(load_emotion_vad())
    for variant in ("finetuned", "base", "random", "bilstm"):
        data = {}
        for k in ("dev", "test"):
            file = (
                f"bilstm/pooled_{k}.npz"
                if variant == "bilstm"
                else f"roberta_full_s42/embeddings_{variant}_{k}.npz"
            )
            with np.load(root / file) as z:
                np.testing.assert_array_equal(z["ids"], splits[k].ids)
                np.testing.assert_array_equal(z["y"], splits[k].y)
                data[k] = {}
                for pool in ("random", "emotion") if variant == "bilstm" else ("cls", "mean"):
                    arr = z[pool]
                    shape = (
                        (len(splits[k]), 512) if variant == "bilstm" else (13, len(splits[k]), 768)
                    )
                    if arr.shape != shape or not np.isfinite(arr).all():
                        raise ValueError(file)
                    data[k][pool] = arr
        if variant != "bilstm":
            for pool in ("cls", "mean"):
                progress = root / f"analysis/progress_{variant}_{pool}.csv"
                if len(pd.read_csv(progress)) != 13:
                    raise ValueError(progress)
                table = f"rq3_layers_{variant}_{pool}.csv"
                archived = pd.read_csv(root / "analysis" / table)
                pd.testing.assert_frame_equal(
                    pd.read_csv(progress).drop(columns="inputs"), archived
                )
                # A different numeric stack can change the byte representation of ALPHAS.
                # Verify the new digest from actual arrays and compare fresh fits numerically.
                fresh = regenerated / progress.name
                if not fresh.is_file() or len(pd.read_csv(fresh)) != 13:
                    raise ValueError(f"Regenerate {table} in a clean folder with --resume-probes")
                saved = probing.layerwise_probe(
                    data["dev"][pool],
                    splits["dev"].y,
                    data["test"][pool],
                    splits["test"].y,
                    va,
                    fresh,
                )
                pd.testing.assert_frame_equal(saved, pd.read_csv(regenerated / table))
                pd.testing.assert_frame_equal(saved, archived, atol=1e-5, rtol=1e-5)
                if pd.read_csv(progress).inputs.iloc[0] != pd.read_csv(fresh).inputs.iloc[0]:
                    print(f"{table}: cache fingerprint differs, checked independent refit")
        print("Verified features", variant, flush=True)
    traces = (root / "traces.txt").read_text(encoding="utf8")
    if traces.count(" selected ") != 56 or traces.count("logits        : (1, 28)") != 2:
        raise ValueError("Incomplete traces")
    old = json.loads((root / "analysis/analysis.json").read_text())
    new = json.loads((regenerated / "analysis.json").read_text())
    for key in (
        "data",
        "comparisons",
        "rq2_human_vs_distance",
        "held_out_distance",
        "rq2_model_vs_distance",
        "rq2_model_vs_human",
        "rq4_human_vs_model",
        "rq5_paired_differences",
        "rq5_curve",
        "frozen_transfer",
        "probes",
        "probe_n",
    ):
        np.testing.assert_equal(len(new[key]), len(old[key]))
        if isinstance(old[key], list) and isinstance(old[key][0], dict):
            for row, reference in zip(new[key], old[key], strict=True):
                compare(row, reference)
        else:
            compare(new[key], old[key])
    for pair in old["pairwise_tests"]:
        compare(
            next(p for p in new["pairwise_tests"] if (p["a"], p["b"]) == (pair["a"], pair["b"])),
            pair,
        )
    print("Verified original paired comparisons and psychological summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument(
        "regenerated",
        type=Path,
        help="Separate analysis directory with fresh probe tables and progress CSVs",
    )
    args = parser.parse_args()
    if args.regenerated.resolve() == (args.runs / "analysis").resolve():
        parser.error("A fresh analysis directory is required")
    validate(args.runs, args.regenerated)
