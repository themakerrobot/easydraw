// Apache-2.0
/* easydraw, teaching: name a few things, draw each a few times, train, then
   draw again and the AI says which it is.

   The quickdraw-100 model turns a drawing into 1024 numbers (its "feat"
   output, the input of its last layer). Saving a drawing keeps those numbers;
   training learns a new last layer on them: a weight for each number and
   each class, softmax over the classes, cross-entropy, gradient descent
   with momentum, 150 rounds over all the drawings, here in the page (a few
   seconds; slow enough that the loss can be seen coming down). Before the layer the
   numbers are square-rooted and set to unit length, which evens out a few
   large ones. Measured on Quick, Draw! classes the model never saw, five
   drawings a class pick the right one of three about 90% of the time.

   A drawing on paper can be shown to the camera instead (js/camera.js): what
   it reads is drawn on the pad. */
import { Classifier } from "./model.js";
import { ko, hasBatchim } from "./names.js";
import { PaperCam } from "./camera.js";

const PAD = 640;
const LINE = Math.round(PAD * 0.042);   // as the game draws
const EVERY = 280;                      // ms between guesses while drawing
const CAM_EVERY = 300;                  // ms between camera reads
const THUMB = 96;                       // saved pictures, for the gallery
const MAX_CLASSES = 8;
const MAX_EACH = 40;
const DIM = 1024;
const EPOCHS = 150, LR = 0.005, MOMENTUM = 0.9, DECAY = 0.01, SCALE = 10;   // training (see the top)
const UNSURE = 0.45;                    // best cosine to a class mean below this: "not sure"
const KEY = "easydraw.teach.v1";
const HEAD_KEY = "easydraw.teach.head.v1";
const FEAT = 2;   // how the numbers were made: 2 = the softened input (model.js). Older ones are read again.
const COLORS = ["#1F5F7A", "#B4451C", "#2E7D4F", "#7A4FB0", "#C08A12", "#1C7FA8", "#B0306A", "#5A6B2E"];
const SUGGEST = ["용", "해골", "등대", "돌고래", "고슴도치", "로봇", "공룡", "우리 반 마스코트"];

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => `${Math.round(p * 100)}%`;
const eulOf = (name) => (hasBatchim(name) ? "을" : "를");

const S = {
  model: null,
  classes: [],      // {id, name, color, examples: [{img, f}]}   f: Float32Array, unit length
  version: 0,       // goes up whenever the drawings change
  head: null,       // the trained layer: {ids, version, W, b, losses, acc}
  sel: null,        // the class drawings are saved into
  mode: "teach",    // teach | train | test
  drawn: false, last: null, busy: false, again: false, at: 0,
  training: false,
  stale: false,     // drawings saved with older numbers: read again once the model is here
  cam: null, camTimer: 0, ink: 0,
};

/* ---------------------------------------------------------------- vectors */

/** The model's numbers as used here: square-rooted, unit length. */
function unit(feat) {
  const v = new Float32Array(feat.length); let n = 0;
  for (let i = 0; i < feat.length; i++) { v[i] = Math.sqrt(Math.max(feat[i], 0)); n += v[i] * v[i]; }
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}

function mean(list) {
  const v = new Float32Array(list[0].length);
  for (const f of list) for (let i = 0; i < v.length; i++) v[i] += f[i];
  let n = 0; for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}

function dot(a, b, at = 0) { let s = 0; for (let i = 0; i < b.length; i++) s += a[at + i] * b[i]; return s; }

function softmax(z) {
  const top = Math.max(...z); let sum = 0;
  const p = z.map((v) => { const e = Math.exp(v - top); sum += e; return e; });
  return p.map((v) => v / sum);
}

const toB64 = (f) => { const b = new Uint8Array(f.buffer, f.byteOffset, f.byteLength); let s = ""; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192)); return btoa(s); };
const fromB64 = (s) => { const b = Uint8Array.from(atob(s), (c) => c.charCodeAt(0)); return new Float32Array(b.buffer); };

/* ---------------------------------------------------------------- training */

const taught = () => S.classes.filter((c) => c.examples.length);
const trainable = () => taught().length >= 2;

/** A new last layer for the classes with drawings, trained a round at a time
    so the page can draw the loss as it goes. */
class Trainer {
  constructor(classes) {
    this.ids = classes.map((c) => c.id);
    this.X = []; this.y = [];
    classes.forEach((c, k) => { for (const e of c.examples) { this.X.push(e.f); this.y.push(k); } });
    const C = classes.length;
    this.C = C; this.W = new Float32Array(C * DIM); this.b = new Float32Array(C);
    this.vW = new Float32Array(C * DIM); this.vb = new Float32Array(C);   // momentum
    this.t = 0; this.losses = []; this.acc = 0;
  }

  logits(f) {
    const z = new Array(this.C);
    for (let k = 0; k < this.C; k++) z[k] = SCALE * dot(this.W, f, k * DIM) + this.b[k];
    return z;
  }

  /** One round over every drawing; returns the loss before the step. */
  step() {
    const { C, X, y, W, b } = this, N = X.length;
    const gW = new Float32Array(C * DIM), gb = new Float32Array(C);
    let loss = 0, right = 0;
    for (let n = 0; n < N; n++) {
      const p = softmax(this.logits(X[n]));
      loss -= Math.log(p[y[n]] + 1e-9);
      if (p.indexOf(Math.max(...p)) === y[n]) right++;
      for (let k = 0; k < C; k++) {
        const g = (p[k] - (k === y[n] ? 1 : 0)) / N;
        gb[k] += g;
        const f = X[n], o = k * DIM, gs = g * SCALE;
        for (let i = 0; i < DIM; i++) gW[o + i] += gs * f[i];
      }
    }
    this.t++;
    for (let i = 0; i < W.length; i++) { this.vW[i] = MOMENTUM * this.vW[i] + gW[i] + DECAY * W[i]; W[i] -= LR * this.vW[i]; }
    for (let k = 0; k < C; k++) { this.vb[k] = MOMENTUM * this.vb[k] + gb[k]; b[k] -= LR * this.vb[k]; }
    loss /= N; this.losses.push(loss); this.acc = right / N;
    return loss;
  }
}

/** Whether the trained layer was trained on the classes as they are now
    (their drawings may have changed since: then it is stale, still usable). */
function headFits() {
  const h = S.head;
  if (!h) return false;
  const ids = taught().map((c) => c.id);
  return ids.length >= 2 && ids.length === h.ids.length && ids.every((id, i) => id === h.ids[i]);
}
const headStale = () => headFits() && S.head.version !== S.version;

/** Which taught class ``f`` is: ``[{cls, p, sim}]``, best first. */
function classify(f) {
  const h = S.head, classes = h.ids.map((id) => S.classes.find((c) => c.id === id));
  const p = softmax(classes.map((_, k) => SCALE * dot(h.W, f, k * DIM) + h.b[k]));
  return classes.map((cls, k) => ({
    cls, p: p[k], sim: dot(f, cls.mean || (cls.mean = mean(cls.examples.map((e) => e.f)))),
  })).sort((a, b) => b.p - a.p);
}

/* ---------------------------------------------------------------- storage */

function dataOf() {
  return { v: 1, feat: FEAT, version: S.version, classes: S.classes.map((c) => ({ id: c.id, name: c.name, color: c.color, examples: c.examples.map((e) => ({ img: e.img, f: toB64(e.f) })) })) };
}

function save() {
  try { localStorage.setItem(KEY, JSON.stringify(dataOf())); return true; }
  catch { toast("브라우저 저장 공간이 꽉 찼어요. 그림을 몇 장 지우거나 파일로 저장해 두세요."); return false; }
}

function saveHead() {
  const h = S.head;
  try {
    if (!h) { localStorage.removeItem(HEAD_KEY); return; }
    localStorage.setItem(HEAD_KEY, JSON.stringify({ feat: FEAT, ids: h.ids, version: h.version, W: toB64(h.W), b: Array.from(h.b), losses: h.losses, acc: h.acc }));
  } catch {}
}

function changed() { S.version++; save(); }

function adopt(data) {
  if (!data || !Array.isArray(data.classes)) throw new Error("bad file");
  S.classes = data.classes.slice(0, MAX_CLASSES).map((c, i) => ({
    id: String(c.id || `c${Date.now()}${i}`),
    name: String(c.name || `그림 ${i + 1}`).slice(0, 16),
    color: COLORS.includes(c.color) ? c.color : COLORS[i % COLORS.length],
    examples: (c.examples || []).slice(0, MAX_EACH)
      .filter((e) => typeof e.img === "string" && e.img.startsWith("data:image/") && typeof e.f === "string")
      .map((e) => ({ img: e.img, f: fromB64(e.f) }))
      .filter((e) => e.f.length === DIM),
  }));
  S.version = Number(data.version) || 0;
  S.sel = S.classes[0]?.id ?? null;
  S.stale = data.feat !== FEAT && S.classes.some((c) => c.examples.length);
}

/** Drawings saved with older numbers: read again from their pictures, and
    the old training dropped. */
async function reread() {
  if (!S.stale) return;
  for (const c of S.classes) {
    for (const e of c.examples) {
      const img = new Image(); img.src = e.img;
      try { await img.decode(); } catch { continue; }
      const cv = Object.assign(document.createElement("canvas"), { width: img.width, height: img.height });
      const g = cv.getContext("2d"); g.fillStyle = "#fff"; g.fillRect(0, 0, cv.width, cv.height); g.drawImage(img, 0, 0);
      const r = await S.model.run(cv);
      if (r) e.f = unit(r.feat);
    }
    c.mean = null;
  }
  S.stale = false; S.head = null; saveHead(); changed();
  toast("AI가 그림을 더 잘 보도록 바뀌었어요. 저장한 그림을 다시 읽었으니 ② 학습하기를 다시 해 주세요");
}

function load() {
  try { const raw = localStorage.getItem(KEY); if (raw) adopt(JSON.parse(raw)); } catch { S.classes = []; S.sel = null; }
  try {
    const h = JSON.parse(localStorage.getItem(HEAD_KEY) || "null");
    if (h && h.feat === FEAT && Array.isArray(h.ids)) {
      const W = fromB64(h.W);
      if (W.length === h.ids.length * DIM) S.head = { ids: h.ids, version: h.version, W, b: Float32Array.from(h.b), losses: h.losses || [], acc: h.acc || 0 };
    }
  } catch { S.head = null; }
}

/* ---------------------------------------------------------------- the pad */

const pad = $("pad");
const ink = pad.getContext("2d", { willReadFrequently: true });

function clearPad() {
  ink.fillStyle = "#fff"; ink.fillRect(0, 0, PAD, PAD);
  S.drawn = false; S.ink = 0;
  $("padHint").hidden = false;
  $("save").disabled = true;
  if (S.mode === "test") showGuess(null);
}

function at(e) {
  const r = pad.getBoundingClientRect();
  return { x: (e.clientX - r.left) * PAD / r.width, y: (e.clientY - r.top) * PAD / r.height };
}

function line(a, b) {
  ink.strokeStyle = "#000"; ink.lineWidth = LINE; ink.lineCap = "round"; ink.lineJoin = "round";
  ink.beginPath(); ink.moveTo(a.x, a.y); ink.lineTo(b.x, b.y); ink.stroke();
}

const current = () => S.classes.find((c) => c.id === S.sel) || null;
const testable = () => headFits();

/** Why the pad cannot be used now, or "". */
function why() {
  if (S.mode === "test") return testable() ? "" : "먼저 ② 학습하기를 해요";
  return current() ? "" : "먼저 가르칠 것을 추가해요";
}

pad.addEventListener("pointerdown", (e) => {
  if (camOn() || !S.model) return;
  const no = why(); if (no) { toast(no); return; }
  e.preventDefault(); pad.setPointerCapture(e.pointerId);
  const p = at(e); S.last = p; line(p, { x: p.x + 0.01, y: p.y });
  S.drawn = true; $("padHint").hidden = true; $("save").disabled = S.mode !== "teach";
});
pad.addEventListener("pointermove", (e) => {
  if (!S.last) return;
  const p = at(e); line(S.last, p); S.last = p;
  if (S.mode === "test" && performance.now() - S.at > EVERY) think();
});
const up = () => { if (!S.last) return; S.last = null; if (S.mode === "test") think(); };
pad.addEventListener("pointerup", up);
pad.addEventListener("pointercancel", up);

/* ---------------------------------------------------------------- the camera */

const camOn = () => !!S.cam?.on;

function camLook() {
  if (!camOn() || S.mode === "train" || why()) return;
  const n = S.cam.read(pad);
  const was = S.ink; S.ink = n;
  S.drawn = n > 0; $("padHint").hidden = S.drawn;
  $("save").disabled = !(S.mode === "teach" && S.drawn);
  if (S.mode === "test") { if (S.drawn) think(); else if (was) showGuess(null); }
}

async function camStart() {
  try {
    S.cam = S.cam || new PaperCam($("cam"));
    await S.cam.start();
  } catch (e) {
    console.error(e); camStop();
    toast("카메라를 쓸 수 없어요. 브라우저의 카메라 권한을 확인해 주세요.");
    return;
  }
  document.body.classList.add("camera");
  $("camBtn").setAttribute("aria-pressed", "true"); $("camBtn").textContent = "그림판으로";
  $("padHint").textContent = "종이에 그린 그림을 네모 안에 비춰 주세요";
  clearInterval(S.camTimer); S.camTimer = setInterval(camLook, CAM_EVERY);
  clearPad(); render();
}

function camStop() {
  clearInterval(S.camTimer); S.camTimer = 0;
  S.cam?.stop();
  document.body.classList.remove("camera");
  $("camBtn").setAttribute("aria-pressed", "false"); $("camBtn").textContent = "카메라로";
  $("padHint").textContent = "여기에 그려요";
}

/* ---------------------------------------------------------------- teaching */

function addClass(name) {
  name = name.trim().slice(0, 16);
  if (!name) return false;
  if (S.classes.length >= MAX_CLASSES) { toast(`${MAX_CLASSES}가지까지 가르칠 수 있어요`); return false; }
  if (S.classes.some((c) => c.name === name)) { toast("이미 있는 이름이에요"); return false; }
  const used = new Set(S.classes.map((c) => c.color));
  const c = { id: `c${Date.now()}`, name, color: COLORS.find((x) => !used.has(x)) || COLORS[0], examples: [] };
  S.classes.push(c); S.sel = c.id;
  changed(); setMode("teach");
  return true;
}

function removeClass(id) {
  const c = S.classes.find((x) => x.id === id);
  if (!c) return;
  if (c.examples.length && !confirm(`'${c.name}'${eulOf(c.name)} 그림 ${c.examples.length}장과 함께 지울까요?`)) return;
  S.classes = S.classes.filter((x) => x.id !== id);
  if (S.sel === id) S.sel = S.classes[0]?.id ?? null;
  changed();
  if (S.mode !== "teach") setMode(S.mode); else render();
}

function thumb(input) {
  const c = Object.assign(document.createElement("canvas"), { width: THUMB, height: THUMB });
  const g = c.getContext("2d"); g.imageSmoothingQuality = "high";
  g.drawImage(input, 0, 0, THUMB, THUMB);
  return c.toDataURL("image/png");
}

/** Keep what is on the pad as a drawing of ``cls``. */
async function keep(cls) {
  if (!S.drawn || !cls) return;
  if (cls.examples.length >= MAX_EACH) { toast(`한 가지에 ${MAX_EACH}장까지 저장해요`); return; }
  const r = await S.model.run(pad);
  if (!r) return;
  cls.examples.push({ img: thumb(r.input), f: unit(r.feat) });
  cls.mean = null;
  S.version++;
  if (!save()) { cls.examples.pop(); S.version--; return; }
  const n = cls.examples.length;
  const more = camOn() ? "다른 종이에 조금 다르게 그려서 더 보여 주세요" : "모양을 조금씩 바꿔 몇 장 더 그려 보세요";
  toast(n === 1 ? `'${cls.name}' 첫 그림! ${more}` : `'${cls.name}' ${n}장째 저장했어요`);
  clearPad(); render();
}

function removeExample(cls, i) {
  cls.examples.splice(i, 1); cls.mean = null;
  changed();
  if (S.mode !== "teach") setMode(S.mode); else render();
}

/* ---------------------------------------------------------------- the training page */

const CW = 560, CH = 260, L = 46, R = 14, T = 16, B = 34;   // the chart, in its viewBox
let lossTop = Math.log(2);

function chartGrid(top) {
  lossTop = top;
  const rows = [0, 0.25, 0.5, 0.75, 1].map((k) => {
    const y = T + (CH - T - B) * (1 - k);
    return `<line x1="${L}" x2="${CW - R}" y1="${y}" y2="${y}"/><text x="${L - 8}" y="${y + 4}" text-anchor="end">${(top * k).toFixed(2)}</text>`;
  }).join("");
  const cols = [0, 50, 100, 150].map((e) => `<text x="${L + (CW - L - R) * e / EPOCHS}" y="${CH - B + 18}" text-anchor="middle">${e}</text>`).join("");
  $("chartGrid").innerHTML = rows + cols +
    `<text class="axis" x="${CW - R}" y="${CH - 2}" text-anchor="end">반복</text><text class="axis" x="${L + 4}" y="${T - 4}">오차</text>`;
}

function chartLine(losses) {
  const pts = losses.map((v, i) => {
    const x = L + (CW - L - R) * (i + 1) / EPOCHS, y = T + (CH - T - B) * (1 - Math.min(v, lossTop) / lossTop);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  $("lossLine").setAttribute("points", pts.join(" "));
  const [x, y] = (pts[pts.length - 1] || "-10,-10").split(",");
  $("lossDot").setAttribute("cx", x); $("lossDot").setAttribute("cy", y);
}

function trainStats(epoch, loss, acc, n) {
  $("statEpoch").textContent = `${epoch} / ${EPOCHS}`;
  $("statLoss").textContent = loss == null ? "–" : loss.toFixed(3);
  $("statAcc").textContent = acc == null ? "–" : `${Math.round(acc * n)} / ${n}`;
}

function showTrain() {
  const cls = taught(), n = cls.reduce((a, c) => a + c.examples.length, 0);
  $("trainCount").textContent = n;
  $("trainSummary").innerHTML = cls.map((c) => `<span class="tag" style="--c:${c.color}">${esc(c.name)} ${c.examples.length}장</span>`).join(" ");
  chartGrid(Math.log(Math.max(cls.length, 2)) * 1.05);
  if (headFits() && !headStale()) {
    chartLine(S.head.losses);
    trainStats(S.head.losses.length, S.head.losses[S.head.losses.length - 1], S.head.acc, n);
    $("trainBtn").textContent = "처음부터 다시 학습"; $("toTest").hidden = false;
  } else {
    chartLine([]); trainStats(0, null, null, n);
    $("trainBtn").textContent = "학습 시작"; $("toTest").hidden = true;
  }
}

function train() {
  if (S.training || !trainable()) return;
  const cls = taught(), n = cls.reduce((a, c) => a + c.examples.length, 0);
  const tr = new Trainer(cls), version = S.version;
  S.training = true;
  $("trainBtn").disabled = true; $("toTest").hidden = true;
  $("teach").classList.add("busy");
  chartGrid(Math.log(cls.length) * 1.05); chartLine([]);
  const frame = () => {          // a round a frame: about two and a half seconds
    tr.step();
    chartLine(tr.losses);
    trainStats(tr.t, tr.losses[tr.losses.length - 1], tr.acc, n);
    if (tr.t < EPOCHS) { requestAnimationFrame(frame); return; }
    S.head = { ids: tr.ids, version, W: tr.W, b: tr.b, losses: tr.losses.map((v) => +v.toFixed(4)), acc: tr.acc };
    saveHead();
    S.training = false;
    $("trainBtn").disabled = false; $("trainBtn").textContent = "처음부터 다시 학습";
    $("toTest").hidden = false; $("teach").classList.remove("busy");
    toast(`학습 끝! 오차 ${tr.losses[0].toFixed(2)} → ${tr.losses[tr.losses.length - 1].toFixed(3)}. 이제 맞혀 보기로 시험해 보세요`);
    render();
  };
  requestAnimationFrame(frame);
}

/* ---------------------------------------------------------------- testing */

async function think() {
  if (S.mode !== "test" || !S.drawn || !testable()) return;
  if (S.busy) { S.again = true; return; }
  S.busy = true; S.at = performance.now();
  try {
    const r = await S.model.run(pad);
    if (S.mode === "test" && S.drawn && r) showGuess(r);
  } catch (err) { console.error(err); }
  S.busy = false;
  if (S.again) { S.again = false; think(); }
}

function bar(c, p, first) {
  return `<li class="${first ? "best" : ""}" style="--c:${c.color}"><b>${esc(c.name)}</b><span class="num">${pct(p)}</span><i style="--p:${(p * 100).toFixed(1)}%"></i></li>`;
}

function showGuess(r) {
  const bubble = $("bubble"), top = $("top");
  if (!r || !testable()) {
    bubble.textContent = $("mini").textContent = "그림을 기다리고 있어요…";
    top.innerHTML = testable() ? S.head.ids.map((id) => S.classes.find((c) => c.id === id)).map((c) => bar(c, 0, false)).join("") : "";
    $("orig").textContent = ""; $("fix").hidden = true;
    return;
  }
  const ranked = classify(unit(r.feat)), best = ranked[0];
  if (best.sim < UNSURE) bubble.textContent = `잘 모르겠어요… 혹시 ${best.cls.name}?`;
  else if (best.p >= 0.75) bubble.innerHTML = `<span class="hit">${esc(best.cls.name)}</span>! 맞죠?`;
  else bubble.innerHTML = `음… <b>${esc(best.cls.name)}</b> 같아요. <span class="maybe">${esc(ranked[1]?.cls.name ?? "")}일 수도 있고요</span>`;
  top.innerHTML = ranked.map((s, i) => bar(s.cls, s.p, i === 0)).join("");
  $("mini").textContent = bubble.textContent;   // the phone's line above the pad
  // what the model would have said with only its own hundred things
  let k = 0; for (let i = 1; i < r.probs.length; i++) if (r.probs[i] > r.probs[k]) k = i;
  const said = ko(S.model.names[k]);
  $("orig").textContent = `가르치기 전의 AI라면 '${said}'${hasBatchim(said) ? "이라고" : "라고"} 했을 거예요 (${pct(r.probs[k])}).`;
  $("fix").hidden = false;
  $("fixChips").innerHTML = taught().map((c) => `<button type="button" class="chip" data-id="${esc(c.id)}" style="--c:${c.color}">${esc(c.name)}</button>`).join("");
}

/* ---------------------------------------------------------------- the page */

function setMode(mode) {
  if (S.training) return;
  if (mode === "train" && !trainable()) { toast("두 가지 이상을 한 장씩은 그려 주세요"); mode = "teach"; }
  if (mode === "test" && !testable()) { toast(trainable() ? "먼저 ② 학습하기를 해요" : "두 가지 이상을 한 장씩은 그려 주세요"); mode = trainable() ? "train" : "teach"; }
  S.mode = mode;
  for (const [id, m] of [["modeTeach", "teach"], ["modeTrain", "train"], ["modeTest", "test"]]) $(id).setAttribute("aria-selected", String(mode === m));
  $("sideTeach").hidden = mode !== "teach";
  $("sideTrain").hidden = mode !== "train";
  $("sideTest").hidden = mode !== "test";
  $("drawArea").hidden = mode === "train";
  $("trainArea").hidden = mode !== "train";
  $("save").hidden = mode !== "teach";
  $("teach").classList.toggle("testing", mode === "test");
  $("teach").classList.toggle("training", mode === "train");
  if (mode === "train") showTrain();
  clearPad(); render();
}

function render() {
  const cur = current();
  $("clist").innerHTML = S.classes.map((c, i) => `
    <li class="${c.id === S.sel && S.mode === "teach" ? "on" : ""}" style="--c:${c.color}">
      <button type="button" class="pick" data-id="${esc(c.id)}"><kbd>${i + 1}</kbd><span class="nm">${esc(c.name)}</span><span class="n num">${c.examples.length}장</span></button>
      <button type="button" class="del" data-del="${esc(c.id)}" aria-label="${esc(c.name)} 지우기" title="지우기">×</button>
    </li>`).join("");
  $("suggest").hidden = S.classes.length >= 3;
  const takenNames = new Set(S.classes.map((c) => c.name));
  $("suggestChips").innerHTML = SUGGEST.filter((s) => !takenNames.has(s)).slice(0, 6)
    .map((s) => `<button type="button" class="chip" data-add="${esc(s)}">+ ${esc(s)}</button>`).join("");
  $("addForm").hidden = S.classes.length >= MAX_CLASSES;

  const prompt = $("prompt");
  if (S.mode === "test") prompt.innerHTML = "아무거나 그려 보세요. AI가 <b>배운 것</b> 중에서 맞혀요";
  else if (!cur) prompt.textContent = "왼쪽에서 가르칠 것을 추가해요";
  else prompt.innerHTML = `<b style="color:${cur.color}">${esc(cur.name)}</b>${esc(eulOf(cur.name))} 그려서 저장해요 <span class="num">(${cur.examples.length}장)</span>`;
  $("save").textContent = cur ? `저장 → ${cur.name}` : "저장";
  $("stale").hidden = !(S.mode === "test" && headStale());

  $("galleryTitle").textContent = cur ? `${cur.name} · ${cur.examples.length}장` : "저장한 그림";
  $("gallery").innerHTML = cur ? cur.examples.map((e, i) =>
    `<button type="button" class="ex" data-ex="${i}" title="눌러서 지우기" style="--c:${cur.color}"><img src="${e.img}" alt="${esc(cur.name)} ${i + 1}"><span>×</span></button>`).join("") : "";
  $("galleryHint").textContent = !cur ? "가르칠 것을 추가하면 그림이 여기에 모여요."
    : cur.examples.length < 3 ? "3장 이상, 모양을 조금씩 바꿔 그리면 잘 배워요. 잘못 저장한 그림은 눌러서 지워요."
    : "잘못 저장한 그림은 눌러서 지워요. 다 모았으면 ② 학습하기로 가요.";

  $("modeTrain").classList.toggle("locked", !trainable());
  $("modeTrain").title = trainable() ? "" : "두 가지 이상을 한 장씩은 그려 주세요";
  $("modeTest").classList.toggle("locked", !testable());
  $("modeTest").title = testable() ? "" : "먼저 ② 학습하기를 해요";
  $("modeTrain").classList.toggle("todo", S.mode !== "train" && trainable() && (!headFits() || headStale()));
  $("keys").hidden = S.mode !== "teach" || camOn() || matchMedia("(pointer: coarse)").matches;
}

function toast(text) {
  const t = $("toast"); t.textContent = text; t.classList.add("on");
  clearTimeout(toast.timer); toast.timer = setTimeout(() => t.classList.remove("on"), 2800);
}

/* ---------------------------------------------------------------- wiring */

$("addForm").addEventListener("submit", (e) => { e.preventDefault(); if (addClass($("addName").value)) $("addName").value = ""; });
$("suggestChips").addEventListener("click", (e) => { const b = e.target.closest("[data-add]"); if (b) addClass(b.dataset.add); });
$("clist").addEventListener("click", (e) => {
  if (S.training) return;
  const del = e.target.closest("[data-del]"); if (del) { removeClass(del.dataset.del); return; }
  const pick = e.target.closest("[data-id]"); if (!pick) return;
  S.sel = pick.dataset.id; if (S.mode !== "teach") setMode("teach"); else render();
});
$("gallery").addEventListener("click", (e) => { const b = e.target.closest("[data-ex]"); if (b && current()) removeExample(current(), Number(b.dataset.ex)); });
$("fixChips").addEventListener("click", (e) => {
  const b = e.target.closest("[data-id]"); if (!b) return;
  const c = S.classes.find((x) => x.id === b.dataset.id);
  if (c) keep(c).then(() => { showGuess(null); render(); });
});
$("modeTeach").addEventListener("click", () => setMode("teach"));
$("modeTrain").addEventListener("click", () => setMode("train"));
$("modeTest").addEventListener("click", () => setMode("test"));
$("trainBtn").addEventListener("click", train);
$("toTest").addEventListener("click", () => setMode("test"));
$("retrain").addEventListener("click", () => { setMode("train"); train(); });
$("clear").addEventListener("click", clearPad);
$("camBtn").addEventListener("click", () => { if (camOn()) { camStop(); clearPad(); render(); } else camStart(); });
$("save").addEventListener("click", () => keep(current()));
$("export").addEventListener("click", () => {
  if (!S.classes.length) { toast("아직 가르친 것이 없어요"); return; }
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(new Blob([JSON.stringify({ app: "easydraw-teach", ...dataOf() })], { type: "application/json" })),
    download: `easydraw-${S.classes.map((c) => c.name).join("-").slice(0, 40)}.json`,
  });
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
$("import").addEventListener("change", async (e) => {
  const file = e.target.files[0]; e.target.value = "";
  if (!file) return;
  if (S.classes.length && !confirm("지금 가르친 것을 이 파일로 바꿀까요?")) return;
  try {
    adopt(JSON.parse(await file.text()));
    await reread();
    S.head = null; saveHead(); changed();
    setMode("teach"); toast(`${S.classes.length}가지를 불러왔어요. ② 학습하기를 해 주세요`);
  } catch { toast("easydraw 가르치기 파일이 아니에요"); }
});
$("reset").addEventListener("click", () => {
  if (!S.classes.length || !confirm("가르친 것을 모두 지울까요?")) return;
  S.classes = []; S.sel = null; S.head = null; saveHead(); changed(); setMode("teach");
});
document.addEventListener("keydown", (e) => {
  if ($("teach").hidden || S.training || e.target.closest("input, textarea")) return;
  if (e.key === "Enter" && S.mode === "teach" && S.drawn) { e.preventDefault(); keep(current()); }
  else if ((e.key === "Backspace" || e.key === "Delete" || e.key === "Escape") && S.mode !== "train") { e.preventDefault(); clearPad(); }
  else if (/^[1-8]$/.test(e.key) && S.classes[Number(e.key) - 1]) {
    S.sel = S.classes[Number(e.key) - 1].id; if (S.mode !== "teach") setMode("teach"); else render();
  }
});
document.addEventListener("visibilitychange", () => { if (document.hidden && camOn()) { camStop(); render(); } });

ink.fillStyle = "#fff"; ink.fillRect(0, 0, PAD, PAD);
load();

(async () => {
  try {
    S.model = await Classifier.load((done, total) => {
      if (total) $("loadBar").style.width = `${Math.round(done / total * 100)}%`;
      $("loadText").textContent = total ? `AI 모델을 받는 중… ${(done / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB` : "AI 모델을 받는 중…";
    });
    if (!S.model.featName) throw new Error("this model has no feat output");
    await reread();
    $("intro").hidden = true; $("teach").hidden = false;
    setMode("teach");
  } catch (err) {
    console.error(err);
    $("loadText").textContent = "AI 모델을 불러오지 못했어요. 인터넷 연결을 확인하고 새로고침해 주세요.";
  }
})();
