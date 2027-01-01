"""Run the actual WebAssembly client locally. Never serve test examples in the demo."""

import argparse
import json
import os
import shutil
import subprocess
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE = Path(__file__).resolve().parent
WORK = BASE.parent / "phase2-private/browser-eval"
DIST = BASE / "dist"
ASSETS = [
    "transformers.min.js",
    "ort.wasm.min.mjs",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
]

PAGE = """<!doctype html><meta charset="utf-8"><script type="module">
const send=async payload=>fetch('log',{method:'POST',body:JSON.stringify(payload)});
try {
  const {loadModel}=await import('./inference.js');
  const predict=await loadModel('model.onnx');
  const examples=await (await fetch('examples.json')).json();
  for (let i=0;i<examples.length;i+=40) {
    const rows=[];
    for (const text of examples.slice(i,i+40)) rows.push(await predict(text));
    await send({i,rows});
  }
  await send({done:true});
} catch(e) { await send({error:String(e)+' '+e.stack}); }
</script>"""


def vendor():
    for name in ASSETS:
        pkg = "@huggingface/transformers" if name.startswith("transformers") else "onnxruntime-web"
        shutil.copyfile(BASE / "node_modules" / pkg / "dist" / name, DIST / name)
    shutil.copyfile(BASE / "inference.js", DIST / "inference.js")


SMOKE = """<script type="module">
const until = async fn => {
  for (let i=0; i<600; i++) {
    if (fn()) return;
    await new Promise(r=>setTimeout(r,50));
  }
  throw Error(document.querySelector('#status').textContent);
};
const send = body => fetch('log',{method:'POST',body:JSON.stringify(body)});
try {
  const run = document.querySelector('#run');
  await until(()=>!run.disabled);
  const rows=[];
  for (const button of document.querySelectorAll('.samples button')) {
    button.click();
    run.click();
    if (document.querySelector('progress').hidden) throw Error('Missing progress');
    await until(()=>!run.disabled);
    const scores = document.querySelectorAll('.row span');
    if (scores.length!==28 || [...scores].some(s=>!s.textContent.endsWith('%')) ||
        document.querySelectorAll('#dots circle').length!==27)
      throw Error(document.querySelector('#status').textContent);
    rows.push(document.querySelector('#result').textContent);
    document.querySelector('#clear').click();
    if (document.querySelector('#result').textContent || !run.disabled)
      throw Error('Stale prediction');
  }
  await send({i:0,rows});
  await send({done:true});
} catch(e) { await send({error:String(e)}); }
</script>"""


def benchmark(kind, browser):
    if kind != "smoke":
        vendor()
    done = threading.Event()
    prefix = "/" + uuid.uuid4().hex + "/"
    files = {
        name: DIST / name
        for name in [*ASSETS, "inference.js", "tokenizer.json", "tokenizer_config.json"]
    }
    files.update({"model.onnx": WORK / f"{kind}.onnx", "examples.json": WORK / "examples.json"})
    n = 3 if kind == "smoke" else len(json.loads(files["examples.json"].read_text()))
    outputs = []
    error = []
    target = WORK / f"{kind}-chrome.json"
    page = PAGE
    if kind == "smoke":
        page = (DIST / "index.html").read_text(encoding="utf8") + SMOKE
        files = {p.name: p for p in DIST.iterdir() if p.is_file()}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == prefix:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(page.encode())
                return
            path = files.get(self.path.removeprefix(prefix))
            if not path or not self.path.startswith(prefix):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header(
                "Content-Type",
                {
                    ".js": "text/javascript",
                    ".css": "text/css",
                    ".mjs": "text/javascript",
                    ".wasm": "application/wasm",
                }.get(path.suffix, "application/octet-stream"),
            )
            self.end_headers()
            with path.open("rb") as f:
                shutil.copyfileobj(f, self.wfile)

        def do_POST(self):
            if self.path != prefix + "log":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            if "error" in body:
                error.append(body["error"])
                done.set()
            elif body.get("done"):
                done.set()
            else:
                assert body["i"] == len(outputs)
                outputs.extend(body["rows"])
                if len(outputs) % 400 == 0 or len(outputs) == 40:
                    print(kind, len(outputs), flush=True)
                    (WORK / f"{kind}.progress").write_text(str(len(outputs)))

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        profile = WORK / ("profile-" + uuid.uuid4().hex)
        with (WORK / f"{kind}-chrome.log").open("w") as log:
            proc = subprocess.Popen(
                [
                    browser,
                    "--headless=new",
                    "--no-first-run",
                    "--disable-background-networking",
                    "--disable-default-apps",
                    "--disable-extensions",
                    "--disable-gpu",
                    "--user-data-dir=" + str(profile),
                    f"http://127.0.0.1:{server.server_port}{prefix}",
                ],
                stdout=log,
                stderr=log,
            )
            try:
                for _ in range(1800):
                    if done.wait(1) or proc.poll() is not None:
                        break
            finally:
                proc.terminate()
                proc.wait(timeout=10)
                server.shutdown()
    if error or len(outputs) != n:
        raise RuntimeError(error or f"Only {len(outputs)}/{n} predictions. Check Chrome log.")
    target.write_text(json.dumps(outputs))
    print(target, n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["fp32", "int8", "smoke"])
    parser.add_argument(
        "--browser",
        default=os.environ.get(
            "CHROME_PATH", r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        ),
    )
    args = parser.parse_args()
    benchmark(args.kind, args.browser)
