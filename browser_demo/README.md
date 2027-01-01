# Circumplex in the browser

Run this from the repository root to preview an existing local build.

```powershell
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory browser_demo/dist
```

Open http://127.0.0.1:8765/ in Chrome. Click **Analyze text** to load the model on demand. Keep the page open to reuse the loaded session. Only serve the generated dist directory. The benchmark uses private inputs.

## Reproduce the comparison

Requires the project environment, cleaned GoEmotions data, validated seed-42 full run with tokenizer and best.pt under `phase2-private/runs/roberta_full_s42`, Node/npm and Chrome. Set CHROME_PATH if installed elsewhere.

```powershell
.\.venv\Scripts\python.exe -m pip install onnx==1.20.1 onnxruntime==1.24.2
npm.cmd ci --prefix browser_demo --ignore-scripts
.\.venv\Scripts\python.exe browser_demo/export.py
.\.venv\Scripts\python.exe browser_demo/benchmark.py int8
.\.venv\Scripts\python.exe browser_demo/build.py
.\.venv\Scripts\python.exe browser_demo/benchmark.py smoke
```

Run the steps in order after changing the model or inference code. If INT8 drops macro-F1 by 0.01 or more, run `benchmark.py fp32` with the same Python executable before repeating the build and smoke test. The build reads the private benchmark outputs. Never reuse stale outputs.

The export replays all 5,379 cleaned test rows and checks PyTorch scores and binary predictions against the saved run. Chrome runs the same tokenizer, sigmoid and single-threaded ONNX Runtime WebAssembly code as the demo, one comment at a time. Both use the original 28 development thresholds with inclusive comparisons. The test set only checks the prespecified deployment criterion. See [benchmark.json](benchmark.json) for scores, model size and decision changes. Sizes are decimal bytes before transport compression.

## Scope

The browser version keeps the examples, mixed predictions, all scores, threshold markers and illustrative map. Neutral has no coordinates. The map uses the original Gradio constants without NRC data. The browser has one fixed model, no Integrated Gradients token attribution and no Gradio API. The [Python app](../demo/app.py) remains available. See the [model card](../MODEL_CARD.md) before interpreting predictions. Research only, never for clinical use.

## Static release

Use a clean build directory. Before uploading its contents to the root of a Static Space,
include the runtime notices for the pinned packages. The build already copies both
font licenses. From the repository root, run

```powershell
Copy-Item browser_demo/node_modules/@huggingface/transformers/LICENSE browser_demo/dist/transformers-LICENSE.txt
Invoke-WebRequest -UseBasicParsing https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/LICENSE -OutFile browser_demo/dist/onnxruntime-LICENSE.txt
Invoke-WebRequest -UseBasicParsing https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/ThirdPartyNotices.txt -OutFile browser_demo/dist/onnxruntime-ThirdPartyNotices.txt
```

Compare the SHA-256 of the hosted `model.onnx` with the selected model in
`benchmark.json`. Open the public app in a fresh browser, run the Mixed example,
and check the selected labels, all 28 scores, map and theme toggle.
