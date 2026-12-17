// Apache-2.0
/* The drawing models in the browser, on ONNX Runtime Web. Drawings never
   leave the page: a model is fetched once, kept in the browser's cache, and
   run here.

   Classifier: easydetect's quickdraw-100 (the classroom's 100 things) or
   quickdraw (all 345), Hugging Face leeyunjai/easydetect-hub. The input is
   cut to the lines, centred, black on white, and then shrunk to 28 x 28 and
   blown up again: the models learnt from Quick, Draw!'s 28 x 28 pictures at
   224, soft-edged, and a sharp drawing reads worse (measured on drawings they
   never saw, top-1 0.763 -> 0.945 for the 100, 0.237 -> 0.829 for the 345).

   models/quickdraw-100-feat.onnx is the 100's model with one more output,
   "feat": the 1024 numbers the last layer reads (after the pooling), so the
   teaching page can remember drawings of its own. Its "probs" are the hub
   model's. The 345's is the hub's file, unchanged.

   Detector: easydetect's quickdraw-det-100 (the 100) or quickdraw-det (all
   345) at 320 (8-bit), which finds each of several drawings on one canvas.
   They learnt from clean strokes drawn again on 640 x 640 canvases, so they
   read the pad whole, sharp, as it is. The 345's is used once the hub has it
   (onHub). */

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/";
const HUB = "https://huggingface.co/leeyunjai/easydetect-hub/resolve/main";
export const MODEL_URL = new URL("../models/quickdraw-100-feat.onnx", import.meta.url).href;
export const NAMES_URL = new URL("../models/quickdraw-100.names.json", import.meta.url).href;
export const MODELS = {
  100: { url: MODEL_URL, names: NAMES_URL, mb: 7.5 },
  345: { url: `${HUB}/quickdraw/ed-s-224-cls/quickdraw-ed-s-224-cls.onnx`,
         names: `${HUB}/quickdraw/ed-s-224-cls/quickdraw-ed-s-224-cls.names.json`, mb: 8.4 },
  det100: { url: `${HUB}/quickdraw-det-100/ed-s-320/quickdraw-det-100-ed-s-320-int8.onnx`,
            names: `${HUB}/quickdraw-det-100/ed-s-320/quickdraw-det-100-ed-s-320.names.json`, mb: 25.4 },
  det345: { url: `${HUB}/quickdraw-det/ed-s-320/quickdraw-det-ed-s-320-int8.onnx`,
            names: `${HUB}/quickdraw-det/ed-s-320/quickdraw-det-ed-s-320.names.json`, mb: 25.9 },
};
const CACHE = "easydraw-models-v2";
const SMALL = 28;   // the pictures the classifiers learnt from

let ort = null;

async function runtime() {
  if (ort) return ort;
  ort = await import(ORT + "ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  return ort;
}

/** A file's bytes: from the browser's cache, or fetched (``onProgress(done,
    total)``) and kept there for next time. */
async function fetchBytes(url, onProgress = () => {}) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch {}
  const hit = cache && await cache.match(url).catch(() => null);
  if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); onProgress(b.length, b.length); return b; }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${url}`);
  const total = Number(res.headers.get("content-length")) || 0;
  let bytes;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader(); const parts = []; let done = 0;
    for (;;) {
      const { value, done: end } = await reader.read();
      if (end) break;
      parts.push(value); done += value.length; onProgress(done, total);
    }
    bytes = new Uint8Array(done); let at = 0;
    for (const p of parts) { bytes.set(p, at); at += p.length; }
  } else {
    bytes = new Uint8Array(await res.arrayBuffer()); onProgress(bytes.length, bytes.length);
  }
  if (cache) cache.put(url, new Response(bytes, { headers: { "content-type": "application/octet-stream" } })).catch(() => {});
  return bytes;
}

async function names(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  const n = await r.json();
  return Object.keys(n).sort((a, b) => a - b).map((k) => n[k]);
}

/** Whether a model is on the hub yet: its class names fetched (small; the
    hub gets a model's files in one upload). */
export async function onHub(which) {
  try {
    const r = await fetch(which.names, { cache: "no-store" });
    if (!r.ok) return false;
    const n = await r.json();
    return !!n && Object.keys(n).length > 0;
  } catch { return false; }
}

async function session(url, onProgress) {
  const [o, bytes] = await Promise.all([runtime(), fetchBytes(url, onProgress)]);
  return o.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
}

const canvas = (w, h) => Object.assign(document.createElement("canvas"), { width: w, height: h });

/** ``px`` (RGBA) as the planar 0-1 float input the models take. */
function planar(px, n) {
  const x = new Float32Array(3 * n);
  for (let p = 0, q = 0; p < n; p++, q += 4) {
    x[p] = px[q] / 255; x[n + p] = px[q + 1] / 255; x[2 * n + p] = px[q + 2] / 255;
  }
  return x;
}

export class Classifier {
  /** Load a classifier (``MODELS[100]`` unless another ``{url, names}`` is
      given) and its class names; ``onProgress(done, total)`` while it
      downloads. */
  static async load(onProgress, which = MODELS[100]) {
    const [s, n] = await Promise.all([session(which.url, onProgress), names(which.names)]);
    const c = new Classifier();
    c.session = s;
    c.inName = s.inputNames[0];
    c.probsName = s.outputNames.includes("probs") ? "probs" : s.outputNames[0];
    c.featName = s.outputNames.includes("feat") ? "feat" : null;
    const shape = s.inputMetadata?.[0]?.shape || [];
    c.size = Number(shape[2]) > 0 ? Number(shape[2]) : 224;
    c.names = n;
    c.queue = Promise.resolve();
    return c;
  }

  /** ``ink`` (a canvas of black lines on white) as the model reads it: cut to
      its lines, the longer side 90% of the input, centred; null when blank. */
  prepare(ink) {
    const P = ink.width, Q = ink.height;
    const px = ink.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, P, Q).data;
    let x0 = P, y0 = Q, x1 = -1, y1 = -1;
    for (let y = 0; y < Q; y++) {
      for (let x = 0; x < P; x++) {
        if (px[(y * P + x) * 4] < 128) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
      }
    }
    if (x1 < 0) return null;
    const N = this.size, side = Math.max(x1 - x0, y1 - y0) + 2, k = 0.9 * N / side;
    const c = canvas(N, N);
    const g = c.getContext("2d", { willReadFrequently: true });
    g.fillStyle = "#fff"; g.fillRect(0, 0, N, N);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    const w = (x1 - x0 + 2) * k, h = (y1 - y0 + 2) * k;
    g.drawImage(ink, x0 - 1, y0 - 1, x1 - x0 + 2, y1 - y0 + 2, (N - w) / 2, (N - h) / 2, w, h);
    return c;
  }

  /** A prepared drawing as the model learnt to see one: 28 x 28, blown up. */
  soften(input) {
    const N = this.size;
    const small = canvas(SMALL, SMALL);
    const s = small.getContext("2d");
    s.imageSmoothingEnabled = true; s.imageSmoothingQuality = "high";
    s.drawImage(input, 0, 0, SMALL, SMALL);
    const big = canvas(N, N);
    const g = big.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "low";   // bilinear
    g.drawImage(small, 0, 0, N, N);
    return big;
  }

  /** Run the model on ``ink``: ``{input, probs, feat}`` (``input`` the
      prepared canvas, sharp, for showing; ``feat`` null if the model has no
      such output); null when nothing is drawn. One run at a time. */
  async run(ink) {
    const input = this.prepare(ink);
    if (!input) return null;
    const N = this.size;
    const px = this.soften(input).getContext("2d").getImageData(0, 0, N, N).data;
    const feeds = { [this.inName]: new ort.Tensor("float32", planar(px, N * N), [1, 3, N, N]) };
    const run = this.queue.then(() => this.session.run(feeds));
    this.queue = run.catch(() => {});
    const out = await run;
    return {
      input,
      probs: Float32Array.from(out[this.probsName].data),
      feat: this.featName ? Float32Array.from(out[this.featName].data) : null,
    };
  }

  /** The likeliest classes for ``ink``: ``[{index, name, p}]``, best first;
      null when nothing is drawn. */
  async guess(ink, k = 5) {
    const r = await this.run(ink);
    if (!r) return null;
    const probs = r.probs;
    const order = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]).slice(0, k);
    return order.map((i) => ({ index: i, name: this.names[i], p: probs[i] }));
  }
}

export class Detector {
  /** Load a detector (``MODELS.det100`` unless another ``{url, names}`` is
      given) and its class names. */
  static async load(onProgress, which = MODELS.det100) {
    const [s, n] = await Promise.all([session(which.url, onProgress), names(which.names)]);
    const d = new Detector();
    d.session = s;
    d.inName = s.inputNames[0];
    const out = s.outputNames;
    d.boxesName = out.includes("boxes") ? "boxes" : out[0];
    d.scoresName = out.includes("scores") ? "scores" : out[1];
    const shape = s.inputMetadata?.[0]?.shape || [];
    d.size = Number(shape[2]) > 0 ? Number(shape[2]) : 320;
    d.names = n;
    d.queue = Promise.resolve();
    return d;
  }

  /** What is drawn on ``ink`` (black lines on white): ``[{box: [x0, y0, x1,
      y1] in ink pixels, score, index, name}]``, best first: each query's best
      class at ``least`` or more, a box covering a better one of the same class
      by more than IoU 0.7 dropped. Null when nothing is drawn. */
  async find(ink, least = 0.3) {
    const S = this.size, W = ink.width, H = ink.height;
    const c = canvas(S, S); const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "medium";
    g.drawImage(ink, 0, 0, S, S);
    const px = g.getImageData(0, 0, S, S).data;
    let any = false;
    for (let q = 0; q < px.length; q += 4) if (px[q] < 128) { any = true; break; }
    if (!any) return null;
    const feeds = { [this.inName]: new ort.Tensor("float32", planar(px, S * S), [1, 3, S, S]) };
    const run = this.queue.then(() => this.session.run(feeds));
    this.queue = run.catch(() => {});
    const out = await run;
    const boxes = out[this.boxesName].data, scores = out[this.scoresName].data;
    const q = out[this.boxesName].dims[1], k = out[this.scoresName].dims[2];
    let logits = false;
    for (let i = 0; i < scores.length; i++) if (scores[i] < 0 || scores[i] > 1) { logits = true; break; }
    const found = [];
    for (let i = 0; i < q; i++) {
      let best = -Infinity, cls = 0;
      for (let j = 0; j < k; j++) { const v = scores[i * k + j]; if (v > best) { best = v; cls = j; } }
      if (logits) best = 1 / (1 + Math.exp(-best));
      if (best < least) continue;
      const cx = boxes[i * 4], cy = boxes[i * 4 + 1], bw = boxes[i * 4 + 2], bh = boxes[i * 4 + 3];
      const clip = (v, hi) => Math.min(Math.max(v, 0), hi);
      found.push({ box: [clip((cx - bw / 2) * W, W), clip((cy - bh / 2) * H, H), clip((cx + bw / 2) * W, W), clip((cy + bh / 2) * H, H)],
                   score: best, index: cls, name: this.names[cls] });
    }
    found.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const f of found) if (!kept.some((o) => o.index === f.index && iou(o.box, f.box) > 0.7)) kept.push(f);
    return kept;
  }
}

function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const i = w * h, u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
  return u > 0 ? i / u : 0;
}
