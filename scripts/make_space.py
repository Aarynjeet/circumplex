"""Build an isolated inference bundle for the validated full RoBERTa checkpoint."""

import argparse
import json
import shutil
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file
from transformers import RobertaConfig

from circumplex.labels import EMOTIONS


def build(run, out):
    config = yaml.safe_load((run / "config.yaml").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    if (
        config["name"] != "roberta_full_s42"
        or metrics["run"] != config["name"]
        or config["model"]["lora"]["enabled"]
    ):
        raise ValueError("Expected the full seed 42 checkpoint")
    state = torch.load(run / "best.pt", weights_only=True, map_location="cpu")
    if state["head.weight"].shape != (len(EMOTIONS), 768):
        raise ValueError("Unexpected classification head")
    out.mkdir(parents=True, exist_ok=False)
    model = out / "model"
    model.mkdir()
    save_file(state, str(model / "model.safetensors"))
    RobertaConfig(
        vocab_size=50265, max_position_embeddings=514, type_vocab_size=1, layer_norm_eps=1e-5
    ).save_pretrained(model)
    config.pop("_meta")
    (model / "config.yaml").write_text(yaml.safe_dump(config))
    (model / "metrics.json").write_text(
        json.dumps({"thresholds": {k: metrics["thresholds"][k] for k in EMOTIONS}})
    )
    (model / "tokenizer").mkdir()
    for name in (
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        shutil.copyfile(run / "tokenizer" / name, model / "tokenizer" / name)
    for name in ("app.py", "requirements.txt"):
        shutil.copyfile(Path("demo") / name, out / name)
    for name in ("LICENSE", "LICENSE-GoEmotions", "MODEL_CARD.md"):
        shutil.copyfile(name, out / name)
    shutil.copytree(
        "data/goemotions", out / "data/goemotions", ignore=shutil.ignore_patterns("*cache*")
    )
    shutil.copytree(
        "src/circumplex",
        out / "src/circumplex",
        ignore=shutil.ignore_patterns("__pycache__"),
        copy_function=shutil.copyfile,
    )
    (out / "README.md").write_text(
        """---
title: Circumplex Emotion Explorer
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: false
---

[Project and experiments](https://github.com/Aarynjeet/circumplex) |
[Model card](MODEL_CARD.md)

Explore full RoBERTa (seed 42) trained on GoEmotions. The map is illustrative.
For research only. Avoid private or sensitive text.
""",
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.run, args.output)
