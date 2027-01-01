"""Select the browser artifact using the requested fixed tolerance, without tuning."""

import hashlib
import json
import shutil

import numpy as np
from benchmark import ASSETS, BASE, DIST, WORK

from circumplex.evaluate import apply_thresholds, macro_f1
from circumplex.labels import EMOTIONS


def read(name):
    return json.loads((WORK / name).read_text())


def main():
    meta = read("metadata.json")
    ref = np.load(WORK / "reference.npz")
    y = ref["y"]
    ids = read("ids.json")
    if y.shape != (5379, 28) or len(ids) != len(y) or list(EMOTIONS) != meta["labels"]:
        raise ValueError("Unexpected labels or population")
    thresholds = meta["thresholds"]
    pred = apply_thresholds(ref["probs"], thresholds)
    baseline = float(macro_f1(y, pred))
    report = dict(
        run=meta["run"],
        cleaned_test_rows=len(y),
        pytorch_macro_f1=baseline,
        fp32_bytes=(WORK / "fp32.onnx").stat().st_size,
    )
    for kind in ("int8", "fp32"):
        rows = read(kind + "-chrome.json")
        scores = np.array([r["scores"] for r in rows])
        if scores.shape != y.shape or not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError("Invalid browser predictions")
        browser = apply_thresholds(scores, thresholds)
        np.testing.assert_array_equal(browser, scores >= thresholds)
        score = float(macro_f1(y, browser))
        model = WORK / (kind + ".onnx")
        with model.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        report[kind] = dict(
            chrome_macro_f1=score,
            drop=baseline - score,
            changed_decisions=int(np.count_nonzero(browser != pred)),
            tokenization_differences=sum(r["ids"] != i for r, i in zip(rows, ids, strict=True)),
            model_bytes=model.stat().st_size,
            sha256=digest,
        )
        if report[kind]["tokenization_differences"]:
            raise ValueError("Browser token IDs differ from PyTorch")
        if baseline - score < 0.01 or kind == "fp32":
            break
    report["selected"] = kind
    report["runtime_bytes"] = (
        sum(
            (DIST / f).stat().st_size
            for f in [
                *ASSETS,
                "inference.js",
                "tokenizer.json",
                "tokenizer_config.json",
            ]
        )
        + (BASE / "worker.js").stat().st_size
    )
    for font in ("inter", "space-grotesk"):
        package = BASE / "node_modules" / "@fontsource-variable" / font
        shutil.copyfile(
            package / "files" / f"{font}-latin-wght-normal.woff2", DIST / f"{font}.woff2"
        )
        shutil.copyfile(package / "LICENSE", DIST / f"{font}-LICENSE.txt")
    for name in ["worker.js", "index.html", "app.js", "style.css", "theme.js"]:
        shutil.copyfile(BASE / name, DIST / name)
    shutil.copyfile(model, DIST / "model.onnx")
    (DIST / "metadata.json").write_text(json.dumps({**meta, "evaluation": report}))
    result = json.dumps(report, indent=2)
    (BASE / "benchmark.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
