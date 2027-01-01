// Shared by the static page and the isolated browser benchmark.
import { RobertaTokenizer, env } from './transformers.min.js';
import * as ort from './ort.wasm.min.mjs';

env.allowRemoteModels = false;
ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

export async function loadModel(url, progress = () => {}) {
  const json = async file => {
    const r = await fetch(new URL(file, import.meta.url));
    if (!r.ok) throw Error('Cannot load ' + file);
    return r.json();
  };
  const tokenizer = new RobertaTokenizer(...await Promise.all(['tokenizer.json','tokenizer_config.json'].map(json)));
  const response = await fetch(url);
  if (!response.ok) throw Error('Model download failed (' + response.status + ')');
  let bytes;
  const size = Number(response.headers.get('content-length'));
  if (size && !response.headers.get('content-encoding') && response.body) {
    bytes = new Uint8Array(size);
    const reader = response.body.getReader();
    let received = 0;
    while (true) {
      const {done,value} = await reader.read();
      if (done) break;
      bytes.set(value,received);
      received += value.length;
      progress(received / size);
    }
    if (received !== size) throw Error('Incomplete model');
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
  }
  progress(1);
  const session = await ort.InferenceSession.create(bytes, {executionProviders:['wasm']});
  return async text => {
    const {input_ids,attention_mask} = tokenizer(text, {truncation:true,max_length:64});
    // Transformers.js truncates after adding special tokens. Preserve RoBERTa's
    // final separator, as the Python fast tokenizer does on long comments.
    if (input_ids.data.length === 64) input_ids.data[63] = BigInt(tokenizer.eos_token_id);
    const feed = {};
    for (const [name,t] of Object.entries({input_ids,attention_mask})) {
      feed[name] = new ort.Tensor('int64', t.data, t.dims);
    }
    const {logits} = await session.run(feed);
    const scores = Array.from(logits.data, x=>1/(1+Math.exp(-x)));
    if (scores.length !== 28 || scores.some(p=>!Number.isFinite(p))) throw Error('Invalid output');
    return {scores, ids:Array.from(input_ids.data, Number)};
  };
}
