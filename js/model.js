// Apache-2.0
/* The drawing classifier in the browser: easydetect's quickdraw-100 model
   (Hugging Face leeyunjai/easydetect-hub) on ONNX Runtime Web. Drawings never
   leave the page: the model is fetched once, kept in the browser's cache, and
   run here. The input is cut to the lines, centred, black on white, and then
   shrunk to 28 x 28 and blown up again: the model learnt from Quick, Draw!'s
   28 x 28 pictures at 224, soft-edged, and a sharp drawing reads worse
   (measured on drawings it never saw, top-1 0.763 sharp, 0.945 soft).

   models/quickdraw-100-feat.onnx is that model with one more output, "feat":
   the 1024 numbers the last layer reads (after the pooling), so the teaching
   page can remember drawings of its own. Its "probs" are the hub model's. */

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/";
export const MODEL_URL = new URL("../models/quickdraw-100-feat.onnx", import.meta.url).href;
export const NAMES_URL = new URL("../models/quickdraw-100.names.json", import.meta.url).href;
const CACHE = "easydraw-models-v2";
const SMALL = 28;   // the pictures the model learnt from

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

export class Classifier {
  /** Load the model and its class names; ``onProgress(done, total)`` while
      the model downloads. */
  static async load(onProgress) {
    const [o, bytes, names] = await Promise.all([
      runtime(),
      fetchBytes(MODEL_URL, onProgress),
      fetch(NAMES_URL).then((r) => { if (!r.ok) throw new Error(`${r.status} ${NAMES_URL}`); return r.json(); }),
    ]);
    const c = new Classifier();
    c.session = await o.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    c.inName = c.session.inputNames[0];
    c.probsName = c.session.outputNames.includes("probs") ? "probs" : c.session.outputNames[0];
    c.featName = c.session.outputNames.includes("feat") ? "feat" : null;
    const shape = c.session.inputMetadata?.[0]?.shape || [];
    c.size = Number(shape[2]) > 0 ? Number(shape[2]) : 224;
    c.names = Object.keys(names).sort((a, b) => a - b).map((k) => names[k]);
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
    const c = Object.assign(document.createElement("canvas"), { width: N, height: N });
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
    const small = Object.assign(document.createElement("canvas"), { width: SMALL, height: SMALL });
    const s = small.getContext("2d");
    s.imageSmoothingEnabled = true; s.imageSmoothingQuality = "high";
    s.drawImage(input, 0, 0, SMALL, SMALL);
    const big = Object.assign(document.createElement("canvas"), { width: N, height: N });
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
    const N = this.size, n = N * N;
    const px = this.soften(input).getContext("2d").getImageData(0, 0, N, N).data;
    const x = new Float32Array(3 * n);
    for (let p = 0, q = 0; p < n; p++, q += 4) {
      x[p] = px[q] / 255; x[n + p] = px[q + 1] / 255; x[2 * n + p] = px[q + 2] / 255;
    }
    const feeds = { [this.inName]: new ort.Tensor("float32", x, [1, 3, N, N]) };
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
