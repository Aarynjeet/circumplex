"""Export the fixed seed-42 classifier and replay the cleaned test set on CPU."""

import ast
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

from circumplex.analysis.report import load_run
from circumplex.data import clean_splits, load_goemotions
from circumplex.evaluate import apply_thresholds, macro_f1
from circumplex.labels import EMOTIONS
from circumplex.models.transformer import TransformerClassifier

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "phase2-private/runs/roberta_full_s42"
WORK = ROOT / "phase2-private/browser-eval"
DIST = ROOT / "browser_demo/dist"


def main():
    torch.set_num_threads(4)
    WORK.mkdir(exist_ok=True)
    DIST.mkdir(exist_ok=True)
    splits = clean_splits(load_goemotions("github"))
    saved = load_run(RUN, splits)
    test = splits["test"]
    if len(test) != 5379 or saved["metrics"]["run"] != RUN.name:
        raise ValueError("Unexpected run or population")
    thresholds = [saved["metrics"]["thresholds"][e] for e in EMOTIONS]
    tok = RobertaTokenizerFast.from_pretrained(RUN / "tokenizer", local_files_only=True)
    config = RobertaConfig(
        vocab_size=50265, max_position_embeddings=514, type_vocab_size=1, layer_norm_eps=1e-5
    )
    config._attn_implementation = "eager"
    model = TransformerClassifier(RobertaModel(config, add_pooling_layer=False), 28).eval()
    model.load_state_dict(
        torch.load(RUN / "best.pt", map_location="cpu", weights_only=True), strict=True
    )
    # Standalone teaching coordinates from the existing demo, independent of NRC.
    positions = next(
        ast.literal_eval(n.value)
        for n in ast.parse((ROOT / "demo/app.py").read_text(encoding="utf8")).body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "POSITIONS"
    )
    assert set(positions) == set(EMOTIONS) - {"neutral"}
    for name in ["tokenizer.json", "tokenizer_config.json"]:
        shutil.copyfile(RUN / "tokenizer" / name, DIST / name)
    (WORK / "metadata.json").write_text(
        json.dumps(dict(labels=EMOTIONS, thresholds=thresholds, positions=positions, run=RUN.name))
    )
    fp = WORK / "fp32.onnx"
    q = WORK / "int8.onnx"
    example = tok("Thank you so much, this made my day!", return_tensors="pt")
    axes = {name: {0: "batch", 1: "length"} for name in ("input_ids", "attention_mask")}
    with torch.no_grad():
        torch.onnx.export(
            model,
            (example.input_ids, example.attention_mask),
            str(fp),
            dynamo=False,
            input_names=list(axes),
            output_names=["logits"],
            opset_version=17,
            dynamic_axes={**axes, "logits": {0: "batch"}},
        )
    quantize_dynamic(
        fp,
        q,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gather"],
    )
    print("Exported", fp.stat().st_size, q.stat().st_size, flush=True)
    ids = tok(test.texts, truncation=True, max_length=64)["input_ids"]
    (WORK / "examples.json").write_text(json.dumps(test.texts))
    (WORK / "ids.json").write_text(json.dumps(ids))
    order = np.argsort([len(x) for x in ids])
    probs = np.empty_like(saved["test_probs"], dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), 32):
            idx = order[start : start + 32]
            batch = tok.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt")
            probs[idx] = model(batch.input_ids, batch.attention_mask).sigmoid().numpy()
            if start % 640 == 0:
                print("PyTorch", start, flush=True)
    np.testing.assert_allclose(probs, saved["test_probs"], atol=5e-5)
    pred = apply_thresholds(probs, thresholds)
    np.testing.assert_array_equal(pred, saved["test_pred"])
    np.savez(WORK / "reference.npz", probs=probs, y=test.y, ids=test.ids)
    print("PyTorch macro-F1", macro_f1(test.y, pred))


if __name__ == "__main__":
    main()
