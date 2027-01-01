const $ = selector => document.querySelector(selector);
const input = $('#comment'), run = $('#run'), status = $('#status'), bar = $('progress');
const samples = [input.value, 'Thanks so much, this made my day!', "I love this team, but I'm disappointed we lost."];
const mb = bytes => (bytes / 1e6).toFixed(1) + ' MB';
const pct = n => (100 * n).toFixed(2) + '%';
let meta, worker, busy = false, ready = false, original, size;

function draw(scores) {
  const data = meta.labels.map((name,i) => ({
    name, p:scores?.[i], t:meta.thresholds[i], on:scores?.[i] >= meta.thresholds[i]
  }));
  if (scores) data.sort((a,b) => b.p - a.p);
  const selected = data.filter(d => d.on);
  const mixed = selected.filter(d => d.name !== 'neutral').length > 1;
  $('#result').textContent = scores ? (mixed ? 'Mixed prediction' : 'Selected labels') : '';
  if (scores && !selected.length) $('#result').textContent = 'No labels reached their thresholds.';
  for (const d of selected) {
    const chip = document.createElement('b');
    chip.textContent = d.name + ' ' + pct(d.p);
    $('#result').append(chip);
  }
  const rows = $('#rows'), dots = $('#dots');
  rows.replaceChildren();
  dots.replaceChildren();
  const hint = selected.length === 1 && selected[0].name === 'neutral' ?
    'Only neutral selected · no map position' : 'Point to a dot to see its label.';
  $('#inspect').textContent = hint;
  for (const {name,p,t,on} of data) {
    const row = document.createElement('div');
    row.className = on ? 'row on' : 'row';
    row.tabIndex = 0;
    const value = scores ? pct(p) : '—';
    row.innerHTML = '<strong>' + name + (on ? ' ✓' : '') + '</strong><span>' + value +
      '</span><small>≥ ' + Math.round(100*t) + '%</small><div class="track"><div></div></div>';
    row.style.setProperty('--width', ((p || 0)*100) + '%');
    row.style.setProperty('--threshold', (t*100) + '%');
    row.setAttribute('aria-label',name + ' ' + value + ', threshold ' + pct(t) +
      (scores ? (on ? ', selected' : ', below threshold') : ''));
    rows.append(row);
    if (name === 'neutral') continue;
    const [x,y] = meta.positions[name];
    const dot = document.createElementNS(dots.namespaceURI,'circle');
    dot.setAttribute('cx',240+118*x);
    dot.setAttribute('cy',165-118*y);
    dot.setAttribute('r',5+12*Math.sqrt(p || 0));
    dot.setAttribute('tabindex',0);
    dot.setAttribute('aria-label',row.getAttribute('aria-label'));
    if (on) dot.classList.add('on');
    dots.prepend(dot);
    for (const element of [row,dot]) {
      const highlight = active => {
        row.classList.toggle('focus',active);
        dot.classList.toggle('focus',active);
        $('#inspect').textContent = active ? name + ' · ' + value + ' · threshold ' + pct(t) : hint;
      };
      for (const event of ['mouseenter','focus','click']) element.addEventListener(event,()=>highlight(true));
      for (const event of ['mouseleave','blur']) element.addEventListener(event,()=>highlight(false));
    }
  }
}

function update() {
  $('#count').textContent = input.value.length + ' / 1000';
  run.disabled = busy || !meta || !input.value.trim();
  if (original !== undefined && original !== input.value) {
    original = undefined;
    draw();
    status.textContent = ready ? 'Ready · Analyze to update scores' : size;
  }
}
function finish() {
  busy = false;
  bar.hidden = true;
  run.firstChild.nodeValue = 'Analyze text ';
  update();
}
function fail() {
  worker?.terminate();
  worker = undefined;
  ready = false;
  finish();
  status.textContent = 'Could not run the model. Check the local server and retry.';
}
run.onclick = () => {
  busy = true;
  update();
  const text = input.value;
  run.firstChild.nodeValue = ready ? 'Analyzing… ' : 'Loading… ';
  bar.hidden = false;
  bar.removeAttribute('value');
  status.textContent = ready ? 'Analyzing locally…' : 'Loading tokenizer and model…';
  try {
    worker ??= new Worker('./worker.js',{type:'module'});
    worker.onerror = fail;
    worker.onmessage = ({data}) => {
      if (data.error) return fail();
      if (data.progress !== undefined) {
        bar.value = data.progress;
        status.textContent = data.progress < 1 ? 'Loading model · ' + Math.floor(data.progress*100) + '%' : 'Starting WebAssembly…';
      } else if (data.running) {
        ready = true;
        bar.removeAttribute('value');
        status.textContent = 'Analyzing locally…';
      } else {
        original = text;
        draw(data.scores);
        status.textContent = 'Analyzed on device · ' + data.ids.length + ' / 64 tokens' + (data.ids.length===64 ? ' · may be truncated' : '');
        finish();
      }
    };
    worker.postMessage(text);
  } catch { fail(); }
};
input.oninput = update;
$('#clear').onclick = () => { input.value = ''; update(); input.focus(); };
document.querySelectorAll('.samples button').forEach((button,i) => {
  button.onclick = () => { input.value = samples[i]; update(); };
});
try {
  meta = await (await fetch('./metadata.json')).json();
  const e = meta.evaluation, model = e[e.selected];
  $('#metrics').innerHTML = 'RoBERTa full · Seed 42 · ' + e.selected.toUpperCase() +
    '<br><strong>' + model.chrome_macro_f1.toFixed(3) + '</strong> browser macro-F1 · cleaned test';
  size = 'First use: ' + mb(model.model_bytes) + ' model + ' + mb(e.runtime_bytes) + ' runtime and tokenizer';
  status.textContent = size;
  draw();
  update();
} catch { status.textContent = 'Unable to read model details. Reload from the local server.'; }
