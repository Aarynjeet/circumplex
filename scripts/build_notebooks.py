"""Generate notebooks/train_kaggle.ipynb and notebooks/analysis.ipynb.

The notebooks are generated (not hand-edited) so their code stays reviewable in
this file and in diffs. Re-run after editing: ``python scripts/build_notebooks.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_URL = "https://github.com/Aarynjeet/circumplex.git"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": [dict(c, id=f"cell-{i:02}") for i, c in enumerate(cells)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


TRAIN = [
    md(f"""
# Circumplex: all GPU training, end to end (Kaggle)

Use a private notebook, Internet on, one CUDA GPU. Pin REVISION to the pushed commit.
For a durable boundary set TRAIN_ONLY=True, save a Run All version and verify its runs/
output. In a fresh session attach that private output, set RESTORE to its parent directory
and set TRAIN_ONLY=False. Alternatively attach both final ZIPs in the same directory.
Local runs take precedence. Only saved or attached files survive a lost session.
An interrupted epoch or individual transfer fit repeats. Keep the outputs private.

Repository {REPO_URL}
"""),
    code(f"""
import os
import subprocess
import sys
from pathlib import Path

import torch

REVISION = ""  # paste the full 40-character pushed commit here
RESTORE = None  # e.g. Path("/kaggle/input/my-private-output")
TRAIN_ONLY = False
assert torch.cuda.is_available(), "Enable a GPU accelerator."
print(torch.__version__, torch.cuda.get_device_name())
WORK = Path("/kaggle/working")
ROOT = Path("/kaggle/temp/circumplex")
SESSION = ROOT.parent / "experiment"
URL = "{REPO_URL}"
ROOT.parent.mkdir(parents=True, exist_ok=True)
if not ROOT.exists():
    subprocess.run(["git", "clone", URL, str(ROOT)], check=True)
os.chdir(ROOT)
assert subprocess.check_output(["git", "remote", "get-url", "origin"], text=True).strip() == URL
if REVISION:
    assert len(REVISION) == 40 and all(c in "0123456789abcdef" for c in REVISION)
    subprocess.run(["git", "checkout", "--detach", REVISION], check=True)
REVISION = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
print("Using revision", REVISION)
os.environ.update(OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2",
                  USE_TF="0", TOKENIZERS_PARALLELISM="false")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"], check=True)
sys.path.insert(0, str(ROOT / "src"))
"""),
    code("""
import shutil

from circumplex.analysis.report import load_run
from circumplex.config import load_config
from circumplex.data import clean_splits, load_goemotions
from circumplex.kaggle import check_grid, completed, restore_runs
from circumplex.utils import git_commit_hash

assert git_commit_hash() == REVISION, "Use a clean checkout"
output = WORK / "runs"
restore_runs(output, REVISION, RESTORE)
for name in ("original.json", "tfidf_sweep.json"):
    if not (output / name).exists():
        shutil.copyfile(ROOT / "runs" / name, output / name)
# Keep generated data, dependency caches and figures outside the checkout and output.
SESSION.mkdir(exist_ok=True)
os.chdir(SESSION)
for name, target in {"runs": output, "configs": ROOT / "configs", "scripts": ROOT / "scripts"}.items():
    if not Path(name).exists():
        Path(name).symlink_to(target, target_is_directory=True)
    assert Path(name).resolve() == target.resolve()
splits = clean_splits(load_goemotions("github"))
assert [len(splits[k]) for k in ("train", "dev", "test")] == [43410, 5377, 5379]


def sh(cmd):
    print(cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def train(config, name, seed=42, extra=""):
    run = Path("runs") / name
    overrides = [f"name={name}", f"seed={seed}", *extra.split()]
    cfg = load_config(config, overrides)
    if not completed(run, cfg, splits):
        module = "baselines" if cfg.model.type == "tfidf_lr" else "train"
        subprocess.run([sys.executable, "-m", "circumplex." + module, "--config", config, "--set", *overrides], check=True)
    assert completed(run, cfg, splits)
    print("Verified", name)


def show(name):
    report = load_run(Path("runs") / name, splits)["metrics"]
    print(name, report["tuned"]["macro_f1"], report["params"], report["train_seconds"])
"""),
    code("""
# 4. Data check + NRC VAD lexicon -> data/emotion_vad.csv (about 1 min)
if not TRAIN_ONLY:
    sh("python scripts/build_vad.py")
"""),
    code("""
# 5. TF-IDF + logistic regression baseline (CPU, about 1 min)
train("configs/tfidf_lr.yaml", "tfidf_lr")
show("tfidf_lr")
"""),
    code("""
# 6. BiLSTM from scratch (about 5 to 10 min)
train("configs/bilstm.yaml", "bilstm")
show("bilstm")
if not TRAIN_ONLY and not all((Path("runs/bilstm") / f).exists() for f in ("pooled_dev.npz", "pooled_test.npz", "frozen_transfer.csv")):
    sh("python scripts/bilstm_probes.py")
"""),
    code("""
# 7. RoBERTa-base: full fine-tuning and LoRA, seed 42 (about 25 to 30 min)
train("configs/transformer_full.yaml", "roberta_full_s42", 42)
show("roberta_full_s42")
train("configs/transformer_lora.yaml", "roberta_lora_s42", 42)
show("roberta_lora_s42")
"""),
    code("""
# 8. Extra seeds for mean ± std (about 50 to 60 min).
for seed in (43, 44):
    train("configs/transformer_full.yaml", f"roberta_full_s{seed}", seed, "output.save_checkpoint=false")
    train("configs/transformer_lora.yaml", f"roberta_lora_s{seed}", seed, "output.save_checkpoint=false")
"""),
    code("""
# 9. Ablations (about 35 to 50 min).
for cfg in ("roberta_pos_weight", "roberta_focal", "lora_r16", "bilstm_maxpool"):
    name = {"lora_r16": "abl_lora_r16_qkvo", "bilstm_maxpool": "abl_bilstm_maxpool"}.get(cfg, f"abl_{cfg}")
    train(f"configs/ablations/{cfg}.yaml", name, 42, "output.save_checkpoint=false")
"""),
    code("""
# 10. RQ3. Resume each completed encoder/split separately.
if not TRAIN_ONLY:
    sh("python scripts/extract_embeddings.py --run runs/roberta_full_s42")
"""),
    code("""
# 11. RQ5. Each completed grid row is saved atomically.
if not TRAIN_ONLY:
    check_grid("runs/bilstm/frozen_transfer.csv", ("random", "emotion"))
    sh("python -m circumplex.transfer --config configs/transfer.yaml")
    check_grid("runs/transfer/results.csv")
"""),
    code("""
# 12. Traces and token attributions
if not TRAIN_ONLY:
    sh("python scripts/trace_example.py --run runs/bilstm > runs/traces.txt")
    sh("python scripts/trace_example.py --run runs/roberta_full_s42 >> runs/traces.txt")
    sh("python scripts/attributions.py --run runs/roberta_full_s42 --out figures/attributions.html")
"""),
    code("""
# 13. All analyses, including trained, pretrained and random layer probes
if not TRAIN_ONLY:
    sh("python scripts/check_leakage.py")
    sh("python scripts/run_analysis.py --main-run roberta_full_s42 --resume-probes")
    print(Path("runs/analysis/results_table.md").read_text())
"""),
    code("""
# 14. Package validated results and weights, excluding the lexicon and raw datasets.
if TRAIN_ONLY:
    print("Training complete. Save runs/ privately and attach it to the next session.")
else:
    sh("python scripts/package_runs.py --require-complete --output /kaggle/working")
"""),
]

ANALYSIS = [
    md("""
# Circumplex: analysis and figures

Use a fresh checkout with the results archive extracted there. Keep local CPU runs separate. Runs on CPU in a few
minutes. Sections whose inputs are missing are skipped and listed under `status`.
"""),
    code("""
import json
from pathlib import Path

from IPython.display import HTML, Image, Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
%cd {ROOT}
"""),
    code("""
import subprocess
import sys

subprocess.run([sys.executable, "scripts/check_leakage.py"], check=True)
subprocess.run([sys.executable, "scripts/run_analysis.py"], check=True)
A = json.loads(Path("runs/analysis/analysis.json").read_text())
A["status"]
"""),
    md("## RQ1: models"),
    code("""
p = Path("runs/analysis/results_table.md")
display(Markdown(p.read_text(encoding="utf8") if p.exists() else "_no runs yet_"))
for t in A.get("pairwise_tests", []):
    print(f"{t['a']} vs {t['b']}: Δ macro-F1 = {t['delta']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}], permutation p = {t['perm_p_value']:.4g}")
for f in ("performance", "training_bilstm", "class_distribution", "rq1_per_class_f1", "calibration"):
    if Path(f"figures/{f}.png").exists():
        display(Image(f"figures/{f}.png"))
"""),
    md("## RQ2: confusion vs valence/arousal distance"),
    code("""
for k in ("rq2_model_vs_distance", "rq2_human_vs_distance", "rq2_model_vs_human"):
    print(k, A.get(k, "No matching artifacts"))
for f in ("rq2_model_confusion_vs_distance", "rq2_human_confusion_vs_distance", "rq2_model_confusion", "rq2_human_confusion"):
    if Path(f"figures/{f}.png").exists():
        display(Image(f"figures/{f}.png"))
"""),
    md("## RQ3: does the embedding space recover valence/arousal?"),
    code("""
for f in ("bilstm_pca","frozen_transfer"):
    if Path(f"figures/{f}.png").exists():
        display(Image(f"figures/{f}.png"))
print(A.get("probes"))
print(json.dumps(A.get("rq3", "No matching artifacts"), indent=1, default=str)[:3000])
for f in ("rq3_layerwise_valence", "rq3_layerwise_arousal", "rq3_pca_finetuned", "rq3_pca_base", "rq3_pca_random"):
    if Path(f"figures/{f}.png").exists():
        display(Image(f"figures/{f}.png"))
"""),
    md("## RQ4: mixed emotions"),
    code("""
print(A.get("rq4_human_vs_model", "No matching artifacts"))
for f in ("rq4_human_npmi", "rq4_model_npmi", "rq4_cardinality"):
    if Path(f"figures/{f}.png").exists():
        display(Image(f"figures/{f}.png"))
"""),
    md("## RQ5: transfer to cognitive distortions"),
    code("""
print(A.get("frozen_transfer"))
print(A.get("rq5_paired_differences", "No matching artifacts"))
if Path("figures/rq5_learning_curves.png").exists():
    display(Image("figures/rq5_learning_curves.png"))
"""),
    md("## Token attributions and error analysis"),
    code("""
if Path("figures/attributions.html").exists():
    display(HTML(Path("figures/attributions.html").read_text()))
errs = Path("runs/roberta_full_s42/errors.jsonl")
if errs.exists():
    for line in errs.read_text().splitlines()[:15]:
        e = json.loads(line)
        print(f"{e['wrong_prob']:.2f} said {e['wrong_label']:<14} gold {e['gold']}  | {e['text'][:90]}")
"""),
]


def main() -> None:
    """Write both notebooks."""
    out = Path(__file__).resolve().parents[1] / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in (("train_kaggle.ipynb", TRAIN), ("analysis.ipynb", ANALYSIS)):
        (out / name).write_text(json.dumps(notebook(cells), indent=1) + "\n")
        print("wrote", out / name)


if __name__ == "__main__":
    main()
