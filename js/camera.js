// Apache-2.0
/* A drawing on paper, through the camera, as the model wants it: black lines
   on white. Only the guide square in the middle of the picture is read.

   1. the square, grey, at WORK x WORK pixels
   2. ink: darker than the paper around it (a local mean, so a shadow or a
      lamp across the page does not turn into ink)
   3. specks, and anything touching the square's edge (fingers, the paper's
      own edge, the desk), dropped
   4. the lines thickened to what the pad draws: about 6% of the drawing's
      size, as LINE is to a drawing on the 640 pad
   Everything stays in the browser. */

const WORK = 256;           // the square is read at this size
const RADIUS = 12;          // local mean: (2R+1)^2 box
const DARK = 0.80;          // ink is darker than this share of the local mean...
const STEP = 16;            // ...and at least this much darker (0-255)
const SPECK = 0.0012;       // parts smaller than this share of the square are dropped
const LEAST = 0.0025;       // less ink than this share: nothing drawn
const STROKE = 0.06;        // line width wanted, as a share of the drawing's longer side
export const GUIDE = 0.8;   // the guide square: this share of the picture's shorter side

export class PaperCam {
  constructor(video) {
    this.video = video;
    this.stream = null;
    this.work = Object.assign(document.createElement("canvas"), { width: WORK, height: WORK });
    this.g = this.work.getContext("2d", { willReadFrequently: true });
  }

  get on() { return !!this.stream; }

  /** Open the camera (the back one on a phone); throws when refused. */
  async start() {
    if (this.stream) return;
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("no camera API");
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    this.video.srcObject = this.stream;
    this.video.muted = true; this.video.playsInline = true;
    await this.video.play().catch(() => {});
  }

  stop() {
    if (this.stream) for (const t of this.stream.getTracks()) t.stop();
    this.stream = null;
    this.video.srcObject = null;
  }

  /** Draw what the guide square shows onto ``out`` as black lines on white;
      returns the number of ink pixels (at WORK x WORK), 0 when there is no
      drawing or no picture yet. ``line``, a share of the square's side, sets
      the line width for the whole square (several drawings on one sheet, as
      the detector reads them) instead of STROKE of the drawing's size. */
  read(out, line = 0) {
    const o = out.getContext("2d");
    const blank = () => { o.fillStyle = "#fff"; o.fillRect(0, 0, out.width, out.height); return 0; };
    const v = this.video, vw = v.videoWidth, vh = v.videoHeight;
    if (!this.stream || !vw || !vh) return blank();
    const side = Math.min(vw, vh) * GUIDE;
    this.g.drawImage(v, (vw - side) / 2, (vh - side) / 2, side, side, 0, 0, WORK, WORK);
    const px = this.g.getImageData(0, 0, WORK, WORK).data;
    const N = WORK, n = N * N;

    // 1. grey, and its integral image for the local mean
    const grey = new Float32Array(n);
    for (let p = 0, q = 0; p < n; p++, q += 4) grey[p] = 0.299 * px[q] + 0.587 * px[q + 1] + 0.114 * px[q + 2];
    const I = new Float64Array((N + 1) * (N + 1));
    for (let y = 0; y < N; y++) {
      let row = 0;
      for (let x = 0; x < N; x++) { row += grey[y * N + x]; I[(y + 1) * (N + 1) + x + 1] = I[y * (N + 1) + x + 1] + row; }
    }

    // 2. ink
    const ink = new Uint8Array(n);
    for (let y = 0; y < N; y++) {
      const y0 = Math.max(0, y - RADIUS), y1 = Math.min(N, y + RADIUS + 1);
      for (let x = 0; x < N; x++) {
        const x0 = Math.max(0, x - RADIUS), x1 = Math.min(N, x + RADIUS + 1);
        const sum = I[y1 * (N + 1) + x1] - I[y0 * (N + 1) + x1] - I[y1 * (N + 1) + x0] + I[y0 * (N + 1) + x0];
        const mean = sum / ((y1 - y0) * (x1 - x0)), g = grey[y * N + x];
        if (g < mean * DARK && mean - g > STEP) ink[y * N + x] = 1;
      }
    }

    // 3. parts: drop specks and whatever touches the edge
    const label = new Int32Array(n), stack = new Int32Array(n);
    let total = 0, next = 0;
    const keep = new Uint8Array(n);
    for (let s = 0; s < n; s++) {
      if (!ink[s] || label[s]) continue;
      next++; let top = 0, size = 0, edge = false; stack[top++] = s; label[s] = next;
      const members = [];
      while (top) {
        const p = stack[--top]; members.push(p); size++;
        const x = p % N, y = (p / N) | 0;
        if (x === 0 || y === 0 || x === N - 1 || y === N - 1) edge = true;
        if (x > 0 && ink[p - 1] && !label[p - 1]) { label[p - 1] = next; stack[top++] = p - 1; }
        if (x < N - 1 && ink[p + 1] && !label[p + 1]) { label[p + 1] = next; stack[top++] = p + 1; }
        if (y > 0 && ink[p - N] && !label[p - N]) { label[p - N] = next; stack[top++] = p - N; }
        if (y < N - 1 && ink[p + N] && !label[p + N]) { label[p + N] = next; stack[top++] = p + N; }
      }
      if (edge || size < SPECK * n) continue;
      for (const p of members) keep[p] = 1;
      total += size;
    }
    if (total < LEAST * n) return blank();

    // 4. thicken: the line width now (twice the area over the outline) to
    //    STROKE of the drawing's size
    let x0 = N, y0 = N, x1 = -1, y1 = -1, outline = 0;
    for (let p = 0; p < n; p++) {
      if (!keep[p]) continue;
      const x = p % N, y = (p / N) | 0;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (!keep[p - 1] || !keep[p + 1] || !keep[p - N] || !keep[p + N]) outline++;
    }
    const width = 2 * total / Math.max(outline, 1);
    const want = line > 0 ? line * N : STROKE * Math.max(x1 - x0, y1 - y0);
    const r = Math.max(0, Math.min(10, Math.round((want - width) / 2)));
    const mask = r ? grow(keep, N, r) : keep;

    // out: black on white, the square scaled to the canvas
    const img = this.g.createImageData(N, N), d = img.data;
    for (let p = 0, q = 0; p < n; p++, q += 4) { const c = mask[p] ? 0 : 255; d[q] = d[q + 1] = d[q + 2] = c; d[q + 3] = 255; }
    this.g.putImageData(img, 0, 0);
    blank();
    o.imageSmoothingEnabled = true; o.imageSmoothingQuality = "high";
    o.drawImage(this.work, 0, 0, out.width, out.height);
    return total;
  }
}

/** ``mask`` grown by ``r`` pixels: a disc, as the max of a few square passes
    (a square, then the square turned 45 degrees). */
function grow(mask, N, r) {
  const a = boxMax(mask, N, r);
  const b = diamond(mask, N, Math.round(r * 1.41));
  const out = new Uint8Array(N * N);
  for (let p = 0; p < out.length; p++) out[p] = a[p] & b[p];
  return out;
}

function boxMax(mask, N, r) {
  const h = new Uint8Array(N * N), out = new Uint8Array(N * N), dist = new Int32Array(N);
  for (let y = 0; y < N; y++) {          // rows: any ink within r to the left or right
    let last = -1e9;
    for (let x = 0; x < N; x++) { if (mask[y * N + x]) last = x; dist[x] = x - last; }
    last = 1e9;
    for (let x = N - 1; x >= 0; x--) { if (mask[y * N + x]) last = x; if (Math.min(dist[x], last - x) <= r) h[y * N + x] = 1; }
  }
  for (let x = 0; x < N; x++) {          // then columns of that
    let last = -1e9;
    for (let y = 0; y < N; y++) { if (h[y * N + x]) last = y; dist[y] = y - last; }
    last = 1e9;
    for (let y = N - 1; y >= 0; y--) { if (h[y * N + x]) last = y; if (Math.min(dist[y], last - y) <= r) out[y * N + x] = 1; }
  }
  return out;
}

/** Grow by ``r`` in the city-block distance (a diamond), by two sweeps. */
function diamond(mask, N, r) {
  const BIG = 1 << 20, d = new Int32Array(N * N);
  for (let p = 0; p < d.length; p++) d[p] = mask[p] ? 0 : BIG;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const p = y * N + x;
    if (x > 0 && d[p - 1] + 1 < d[p]) d[p] = d[p - 1] + 1;
    if (y > 0 && d[p - N] + 1 < d[p]) d[p] = d[p - N] + 1;
  }
  for (let y = N - 1; y >= 0; y--) for (let x = N - 1; x >= 0; x--) {
    const p = y * N + x;
    if (x < N - 1 && d[p + 1] + 1 < d[p]) d[p] = d[p + 1] + 1;
    if (y < N - 1 && d[p + N] + 1 < d[p]) d[p] = d[p + N] + 1;
  }
  const out = new Uint8Array(N * N);
  for (let p = 0; p < out.length; p++) out[p] = d[p] <= r ? 1 : 0;
  return out;
}
