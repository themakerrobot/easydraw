// Apache-2.0
/* easydraw, teaching: name a few things, draw each a few times, then draw
   again and the AI says which it is.

   Nothing is trained. The quickdraw-100 model turns a drawing into 1024
   numbers (its "feat" output, the input of its last layer); each saved
   drawing keeps those numbers, each class is the mean of its drawings, and a
   new drawing goes to the class whose mean points the same way (cosine). The
   square root before the comparison evens out a few large numbers; measured
   on Quick, Draw! classes the model never saw, five drawings a class pick the
   right one of three about 90% of the time. */
import { Classifier } from "./model.js";
import { ko, hasBatchim } from "./names.js";

const PAD = 640;
const LINE = Math.round(PAD * 0.042);   // as the game draws
const EVERY = 280;                      // ms between guesses while drawing
const THUMB = 96;                       // saved pictures, for the gallery
const MAX_CLASSES = 8;
const MAX_EACH = 40;
const T = 20;                           // softmax temperature on the cosines
const UNSURE = 0.5;                     // below this best cosine: "not sure"
const KEY = "easydraw.teach.v1";
const COLORS = ["#1F5F7A", "#B4451C", "#2E7D4F", "#7A4FB0", "#C08A12", "#1C7FA8", "#B0306A", "#5A6B2E"];
const SUGGEST = ["용", "해골", "등대", "돌고래", "고슴도치", "로봇", "공룡", "우리 반 마스코트"];

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => `${Math.round(p * 100)}%`;

const S = {
  model: null,
  classes: [],      // {id, name, color, examples: [{img, f}]}   f: Float32Array, unit length
  sel: null,        // the class drawings are saved into
  mode: "teach",    // teach | test
  drawn: false, last: null, busy: false, again: false, at: 0,
};

/* ---------------------------------------------------------------- vectors */

/** The model's numbers as compared here: square-rooted, unit length. */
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

function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }

const toB64 = (f) => { const b = new Uint8Array(f.buffer, f.byteOffset, f.byteLength); let s = ""; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192)); return btoa(s); };
const fromB64 = (s) => { const b = Uint8Array.from(atob(s), (c) => c.charCodeAt(0)); return new Float32Array(b.buffer); };

/** Which taught class ``f`` is: ``[{cls, sim, p}]``, best first, over the
    classes that have drawings. */
function classify(f) {
  const ready = S.classes.filter((c) => c.examples.length);
  const sims = ready.map((c) => ({ cls: c, sim: dot(f, c.mean || (c.mean = mean(c.examples.map((e) => e.f)))) }));
  const top = Math.max(...sims.map((s) => s.sim));
  let z = 0; for (const s of sims) { s.p = Math.exp(T * (s.sim - top)); z += s.p; }
  for (const s of sims) s.p /= z;
  return sims.sort((a, b) => b.p - a.p);
}

/* ---------------------------------------------------------------- storage */

function save() {
  const data = { v: 1, classes: S.classes.map((c) => ({ id: c.id, name: c.name, color: c.color, examples: c.examples.map((e) => ({ img: e.img, f: toB64(e.f) })) })) };
  try { localStorage.setItem(KEY, JSON.stringify(data)); return true; }
  catch { toast("브라우저 저장 공간이 꽉 찼어요. 그림을 몇 장 지우거나 파일로 저장해 두세요."); return false; }
}

function adopt(data) {
  if (!data || !Array.isArray(data.classes)) throw new Error("bad file");
  const classes = data.classes.slice(0, MAX_CLASSES).map((c, i) => ({
    id: String(c.id || `c${Date.now()}${i}`),
    name: String(c.name || `그림 ${i + 1}`).slice(0, 16),
    color: COLORS.includes(c.color) ? c.color : COLORS[i % COLORS.length],
    examples: (c.examples || []).slice(0, MAX_EACH)
      .filter((e) => typeof e.img === "string" && e.img.startsWith("data:image/") && typeof e.f === "string")
      .map((e) => ({ img: e.img, f: fromB64(e.f) }))
      .filter((e) => e.f.length === 1024),
  }));
  S.classes = classes;
  S.sel = classes[0]?.id ?? null;
}

function load() {
  try { const raw = localStorage.getItem(KEY); if (raw) adopt(JSON.parse(raw)); } catch { S.classes = []; S.sel = null; }
}

/* ---------------------------------------------------------------- the pad */

const pad = $("pad");
const ink = pad.getContext("2d", { willReadFrequently: true });

function clearPad() {
  ink.fillStyle = "#fff"; ink.fillRect(0, 0, PAD, PAD);
  S.drawn = false;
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

function canDraw() { return S.model && (S.mode === "test" ? testable() : !!current()); }

pad.addEventListener("pointerdown", (e) => {
  if (!canDraw()) { toast(S.mode === "test" ? "두 가지 이상을 한 장씩은 가르쳐 주세요" : "먼저 가르칠 것을 추가해요"); return; }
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

/* ---------------------------------------------------------------- teaching */

const current = () => S.classes.find((c) => c.id === S.sel) || null;
const testable = () => S.classes.filter((c) => c.examples.length).length >= 2;

function addClass(name) {
  name = name.trim().slice(0, 16);
  if (!name) return false;
  if (S.classes.length >= MAX_CLASSES) { toast(`${MAX_CLASSES}가지까지 가르칠 수 있어요`); return false; }
  if (S.classes.some((c) => c.name === name)) { toast("이미 있는 이름이에요"); return false; }
  const used = new Set(S.classes.map((c) => c.color));
  const c = { id: `c${Date.now()}`, name, color: COLORS.find((x) => !used.has(x)) || COLORS[0], examples: [] };
  S.classes.push(c); S.sel = c.id;
  save(); setMode("teach"); render();
  return true;
}

function removeClass(id) {
  const c = S.classes.find((x) => x.id === id);
  if (!c) return;
  if (c.examples.length && !confirm(`'${c.name}'${eulOf(c.name)} 그림 ${c.examples.length}장과 함께 지울까요?`)) return;
  S.classes = S.classes.filter((x) => x.id !== id);
  if (S.sel === id) S.sel = S.classes[0]?.id ?? null;
  if (S.mode === "test" && !testable()) setMode("teach");
  save(); render();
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
  if (!save()) { cls.examples.pop(); return; }
  const n = cls.examples.length;
  toast(n === 1 ? `'${cls.name}' 첫 그림! 모양을 조금씩 바꿔 몇 장 더 그려 보세요` : `'${cls.name}' ${n}장째 저장했어요`);
  clearPad(); render();
}

function removeExample(cls, i) {
  cls.examples.splice(i, 1); cls.mean = null;
  if (S.mode === "test" && !testable()) setMode("teach");
  save(); render();
}

/* ---------------------------------------------------------------- testing */

async function think() {
  if (S.mode !== "test" || !S.drawn) return;
  if (S.busy) { S.again = true; return; }
  S.busy = true; S.at = performance.now();
  try {
    const r = await S.model.run(pad);
    if (S.mode === "test" && S.drawn && r) showGuess(r);
  } catch (err) { console.error(err); }
  S.busy = false;
  if (S.again) { S.again = false; think(); }
}

function showGuess(r) {
  const bubble = $("bubble"), top = $("top");
  if (!r) {
    bubble.textContent = $("mini").textContent = "그림을 기다리고 있어요…";
    top.innerHTML = classesForBars().map((c) => bar(c, 0, false)).join("");
    $("orig").textContent = ""; $("fix").hidden = true;
    return;
  }
  const f = unit(r.feat), ranked = classify(f), best = ranked[0];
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
  $("fixChips").innerHTML = S.classes.map((c) => `<button type="button" class="chip" data-id="${esc(c.id)}" style="--c:${c.color}">${esc(c.name)}</button>`).join("");
}

function classesForBars() { return S.classes.filter((c) => c.examples.length); }

function bar(c, p, first) {
  return `<li class="${first ? "best" : ""}" style="--c:${c.color}"><b>${esc(c.name)}</b><span class="num">${pct(p)}</span><i style="--p:${(p * 100).toFixed(1)}%"></i></li>`;
}

/* ---------------------------------------------------------------- the page */

const eulOf = (name) => (hasBatchim(name) ? "을" : "를");

function setMode(mode) {
  if (mode === "test" && !testable()) { toast("두 가지 이상을 한 장씩은 가르쳐 주세요"); mode = "teach"; }
  S.mode = mode;
  $("modeTeach").setAttribute("aria-selected", String(mode === "teach"));
  $("modeTest").setAttribute("aria-selected", String(mode === "test"));
  $("sideTeach").hidden = mode !== "teach";
  $("sideTest").hidden = mode !== "test";
  $("save").hidden = mode !== "teach";
  $("teach").classList.toggle("testing", mode === "test");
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
  const taken = new Set(S.classes.map((c) => c.name));
  $("suggestChips").innerHTML = SUGGEST.filter((s) => !taken.has(s)).slice(0, 6)
    .map((s) => `<button type="button" class="chip" data-add="${esc(s)}">+ ${esc(s)}</button>`).join("");
  $("addForm").hidden = S.classes.length >= MAX_CLASSES;

  const prompt = $("prompt");
  if (S.mode === "test") prompt.innerHTML = "아무거나 그려 보세요. AI가 <b>배운 것</b> 중에서 맞혀요";
  else if (!cur) prompt.textContent = "왼쪽에서 가르칠 것을 추가해요";
  else prompt.innerHTML = `<b style="color:${cur.color}">${esc(cur.name)}</b>${esc(eulOf(cur.name))} 그려서 저장해요 <span class="num">(${cur.examples.length}장)</span>`;
  $("save").textContent = cur ? `저장 → ${cur.name}` : "저장";

  $("galleryTitle").textContent = cur ? `${cur.name} · ${cur.examples.length}장` : "저장한 그림";
  $("gallery").innerHTML = cur ? cur.examples.map((e, i) =>
    `<button type="button" class="ex" data-ex="${i}" title="눌러서 지우기" style="--c:${cur.color}"><img src="${e.img}" alt="${esc(cur.name)} ${i + 1}"><span>×</span></button>`).join("") : "";
  $("galleryHint").textContent = !cur ? "가르칠 것을 추가하면 그림이 여기에 모여요."
    : cur.examples.length < 3 ? "3장 이상, 모양을 조금씩 바꿔 그리면 잘 배워요. 잘못 저장한 그림은 눌러서 지워요."
    : "잘못 저장한 그림은 눌러서 지워요.";

  const ok = testable();
  $("modeTest").classList.toggle("locked", !ok);
  $("modeTest").title = ok ? "" : "두 가지 이상을 한 장씩은 가르쳐 주세요";
  $("keys").hidden = S.mode !== "teach" || matchMedia("(pointer: coarse)").matches;
}

function toast(text) {
  const t = $("toast"); t.textContent = text; t.classList.add("on");
  clearTimeout(toast.timer); toast.timer = setTimeout(() => t.classList.remove("on"), 2600);
}

/* ---------------------------------------------------------------- wiring */

$("addForm").addEventListener("submit", (e) => { e.preventDefault(); if (addClass($("addName").value)) $("addName").value = ""; });
$("suggestChips").addEventListener("click", (e) => { const b = e.target.closest("[data-add]"); if (b) addClass(b.dataset.add); });
$("clist").addEventListener("click", (e) => {
  const del = e.target.closest("[data-del]"); if (del) { removeClass(del.dataset.del); return; }
  const pick = e.target.closest("[data-id]"); if (!pick) return;
  S.sel = pick.dataset.id; if (S.mode !== "teach") setMode("teach"); else render();
});
$("gallery").addEventListener("click", (e) => { const b = e.target.closest("[data-ex]"); if (b && current()) removeExample(current(), Number(b.dataset.ex)); });
$("fixChips").addEventListener("click", (e) => {
  const b = e.target.closest("[data-id]"); if (!b) return;
  const c = S.classes.find((x) => x.id === b.dataset.id);
  if (c) keep(c).then(() => showGuess(null));
});
$("modeTeach").addEventListener("click", () => setMode("teach"));
$("modeTest").addEventListener("click", () => setMode("test"));
$("clear").addEventListener("click", clearPad);
$("save").addEventListener("click", () => keep(current()));
$("export").addEventListener("click", () => {
  if (!S.classes.length) { toast("아직 가르친 것이 없어요"); return; }
  const data = { app: "easydraw-teach", v: 1, classes: S.classes.map((c) => ({ id: c.id, name: c.name, color: c.color, examples: c.examples.map((e) => ({ img: e.img, f: toB64(e.f) })) })) };
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(new Blob([JSON.stringify(data)], { type: "application/json" })),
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
    save(); setMode("teach"); toast(`${S.classes.length}가지를 불러왔어요`);
  } catch { toast("easydraw 가르치기 파일이 아니에요"); }
});
$("reset").addEventListener("click", () => {
  if (!S.classes.length || !confirm("가르친 것을 모두 지울까요?")) return;
  S.classes = []; S.sel = null; save(); setMode("teach");
});
document.addEventListener("keydown", (e) => {
  if ($("teach").hidden || e.target.closest("input, textarea")) return;
  if (e.key === "Enter" && S.mode === "teach" && S.drawn) { e.preventDefault(); keep(current()); }
  else if (e.key === "Backspace" || e.key === "Delete" || e.key === "Escape") { e.preventDefault(); clearPad(); }
  else if (/^[1-8]$/.test(e.key) && S.classes[Number(e.key) - 1]) {
    S.sel = S.classes[Number(e.key) - 1].id; if (S.mode !== "teach") setMode("teach"); else render();
  }
});

ink.fillStyle = "#fff"; ink.fillRect(0, 0, PAD, PAD);
load();

(async () => {
  try {
    S.model = await Classifier.load((done, total) => {
      if (total) $("loadBar").style.width = `${Math.round(done / total * 100)}%`;
      $("loadText").textContent = total ? `AI 모델을 받는 중… ${(done / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB` : "AI 모델을 받는 중…";
    });
    if (!S.model.featName) throw new Error("this model has no feat output");
    $("intro").hidden = true; $("teach").hidden = false;
    setMode("teach");
  } catch (err) {
    console.error(err);
    $("loadText").textContent = "AI 모델을 불러오지 못했어요. 인터넷 연결을 확인하고 새로고침해 주세요.";
  }
})();
