# ruff: noqa: E402
"""Gradio demo for local CPU use or a ZeroGPU Space."""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

HOSTED = bool(os.getenv("SPACE_ID"))
if HOSTED:
    import spaces

import gradio as gr
import numpy as np
import torch
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").exists() else HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from circumplex.analysis.attribution import clean_token, integrated_gradients
from circumplex.data import Vocab
from circumplex.labels import EMOTIONS
from circumplex.train import load_trained

# Original schematic for teaching, independent of the restricted research lexicon.
# Qualitative positions: unpleasant to pleasant, low to high activation.
POSITIONS = {
    "admiration": (0.65, 0.3),
    "amusement": (0.75, 0.5),
    "anger": (-0.8, 0.8),
    "annoyance": (-0.55, 0.33),
    "approval": (0.5, -0.18),
    "caring": (0.65, -0.25),
    "confusion": (-0.25, 0.2),
    "curiosity": (0.24, 0.43),
    "desire": (0.44, 0.54),
    "disappointment": (-0.64, -0.4),
    "disapproval": (-0.53, 0.04),
    "disgust": (-0.88, 0.4),
    "embarrassment": (-0.44, 0.5),
    "excitement": (0.68, 0.9),
    "fear": (-0.7, 0.92),
    "gratitude": (0.76, 0.06),
    "grief": (-0.93, -0.35),
    "joy": (0.94, 0.55),
    "love": (0.94, 0.23),
    "nervousness": (-0.38, 0.78),
    "optimism": (0.52, 0.39),
    "pride": (0.55, 0.18),
    "realization": (0.04, 0.15),
    "relief": (0.63, -0.7),
    "remorse": (-0.53, -0.63),
    "sadness": (-0.8, -0.74),
    "surprise": (0.08, 0.87),
}


def available():
    if (ROOT / "model/model.safetensors").exists():
        return {"RoBERTa full (seed 42)": ROOT / "model"}
    base = ROOT / "runs"
    dirs = [base / name for name in ("bilstm", "tfidf_lr", "roberta_lora_s42", "roberta_full_s42")]
    if os.getenv("CIRCUMPLEX_MODEL_DIR"):
        dirs = [Path(os.environ["CIRCUMPLEX_MODEL_DIR"])]
    return {
        p.name: p
        for p in dirs
        if (p / "metrics.json").is_file()
        and ((p / "best.pt").is_file() or (p / "model.joblib").is_file())
    }


@lru_cache(maxsize=3)
def load(path):
    metrics = json.loads((path / "metrics.json").read_text())
    thresholds = np.array([metrics["thresholds"][e] for e in EMOTIONS])
    if (path / "model.safetensors").exists():
        from safetensors.torch import load_model
        from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

        from circumplex.config import load_config
        from circumplex.models.transformer import TransformerClassifier

        cfg = load_config(path / "config.yaml")
        encoder = RobertaModel(RobertaConfig.from_pretrained(path), add_pooling_layer=False)
        model = TransformerClassifier(encoder, len(EMOTIONS), cfg.model.dropout)
        load_model(model, str(path / "model.safetensors"), strict=True)
        tok = RobertaTokenizerFast.from_pretrained(path / "tokenizer", local_files_only=True)
        return model.eval(), tok, cfg, thresholds
    if metrics["model_type"] == "tfidf_lr":
        import joblib

        from circumplex.baselines import TfidfLogReg

        model = TfidfLogReg({})
        model.word, model.char, model.clf = joblib.load(path / "model.joblib")
        return model, None, None, thresholds
    return (*load_trained(path, torch.device("cpu")), thresholds)


@torch.no_grad()
def predict(text, model, tok, cfg):
    if tok is None:
        scores = model.predict_proba([text])[0]
    else:
        if isinstance(tok, Vocab):
            ids = torch.tensor([tok.encode(text, cfg.data.max_len)])
            mask = torch.ones_like(ids)
        else:
            enc = tok(text, truncation=True, max_length=cfg.data.max_len, return_tensors="pt")
            ids, mask = enc["input_ids"], enc["attention_mask"]
        device = next(model.parameters()).device
        scores = torch.sigmoid(model(ids.to(device), mask.to(device)))[0].cpu().numpy()
    if scores.shape != (28,) or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Expected 28 probability scores")
    return scores


def va_figure(scores, selected):
    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    ax.set(
        xlim=(-1.12, 1.12),
        ylim=(-1.15, 1.15),
        xticks=[],
        yticks=[],
        xlabel="Unpleasant                         Pleasant",
        ylabel="Low activation                    High activation",
    )
    ax.axhline(0, color="#c3cedb", lw=1)
    ax.axvline(0, color="#c3cedb", lw=1)
    angle = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(angle), np.sin(angle), color="#dde6ef")
    for e, (x, y) in POSITIONS.items():
        active = e in selected
        ax.scatter(
            x, y, s=18 + 480 * scores[e], color="#00756c" if active else "#9faec4", alpha=0.86
        )
    for e in [e for e in scores if e in selected and e != "neutral"][:4]:
        x, y = POSITIONS[e]
        ax.annotate(
            e,
            (x, y),
            xytext=(-6 if x > 0 else 6, 9),
            textcoords="offset points",
            ha="right" if x > 0 else "left",
            fontsize=9,
            bbox=dict(fc="white", ec="none", alpha=0.8),
        )
    ax.set_title("Illustrative affect map", loc="left", weight="bold")
    return fig


def analyse(text, name):
    text = (text or "").strip()
    if not text or len(text) > 1000:
        raise gr.Error("Enter a short comment of 1 to 1,000 characters.")
    paths = available()
    if name not in paths:
        raise gr.Error("Choose a loaded model.")
    model, tok, cfg, thresholds = load(paths[name])
    probs = predict(text, model, tok, cfg)
    scores = {EMOTIONS[j]: float(probs[j]) for j in np.argsort(-probs)}
    on = [e for e in scores if scores[e] >= thresholds[EMOTIONS.index(e)]]
    mixed = len(set(on) - {"neutral"}) > 1
    summary = (
        ("**Mixed prediction**" if mixed else "**Predicted labels**")
        + "  \n"
        + (", ".join(on) or "No scores crossed their thresholds.")
    )
    spans = []
    if tok is not None and not isinstance(tok, Vocab):
        top = next(iter(scores))
        ig = integrated_gradients(model, tok, text, top, steps=20, max_len=cfg.data.max_len)
        scale = max(map(abs, ig["attributions"])) or 1
        spans = [
            (clean_token(t), a / scale)
            for t, a in zip(ig["tokens"], ig["attributions"], strict=True)
            if t not in tok.all_special_tokens
        ]
        summary += f"\n\nToken highlights explain {top}."
    rows = [
        [e, round(p, 5), float(thresholds[EMOTIONS.index(e)]), "Yes" if e in on else ""]
        for e, p in scores.items()
    ]
    return summary, va_figure(scores, on), rows, gr.update(value=spans, visible=bool(spans))


def build_demo():
    models = list(available())
    if not models:
        raise RuntimeError("Run the baseline or restore a trained checkpoint under runs/ first.")
    with gr.Blocks(
        title="Circumplex | Emotion explorer",
        theme=gr.themes.Soft(primary_hue="teal"),
        analytics_enabled=False,
    ) as app:
        gr.Markdown(
            "# Circumplex\nExplore how a classifier labels short English comments. **Research only.** These scores cannot diagnose anyone or measure their feelings. Avoid private text."
        )
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(
                    label="Comment",
                    lines=3,
                    max_lines=6,
                    placeholder="I'm excited to move, but I'll miss this place.",
                )
                model = gr.Radio(
                    models, value=models[0], label="Model", interactive=len(models) > 1
                )
                submit = gr.Button("Analyse comment", variant="primary")
                gr.Examples(
                    [
                        "Thanks so much, this made my day!",
                        "I'm excited but also nervous about tomorrow.",
                        "I love this team, but I'm disappointed we lost.",
                    ],
                    inputs=text,
                )
                summary = gr.Markdown()
                highlights = gr.HighlightedText(label="Integrated gradients", visible=False)
            with gr.Column():
                plot = gr.Plot(show_label=False)
                gr.Markdown(
                    "Larger dots indicate higher scores. Teal marks selected emotions. The map uses illustrative positions and labels up to four selections. Neutral has no position."
                )
        gr.Markdown(
            "### All 28 scores\nEach label has its own development threshold. Scores need not sum to one. Neural inputs truncate at 64 tokens. Sarcasm and missing context can mislead every model."
        )
        table = gr.Dataframe(
            headers=["Label", "Score", "Threshold", "Selected"],
            datatype=["str", "number", "number", "str"],
            interactive=False,
        )
        for i, event in enumerate((submit.click, text.submit, model.input)):
            event(
                analyse,
                [text, model],
                [summary, plot, table, highlights],
                api_name="analyse" if i == 0 else False,
            )
    return app


if HOSTED:
    load(ROOT / "model")[0].to("cuda")
    analyse = spaces.GPU(duration=30)(analyse)


if __name__ == "__main__":
    build_demo().launch(show_error=False)
