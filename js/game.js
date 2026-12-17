// Apache-2.0
/* easydraw's drawing rounds: a word (or several) to draw, and an AI that
   guesses as you draw.

   Chosen on the start card:
   * how: one word at a time (a classifier: it reads the whole drawing and
     names one thing), or several words on one drawing (a detector: it finds
     each thing and boxes it)
   * the things the AI knows: the classroom's 100, or all 345 (several
     words: the 345 once the hub has that detector, the 100 until then)
   * a topic, how many rounds (or no end), the clock on or off, a score or not
   With the clock and the score off it is practice rather than a game: no
   time's up, no points, the next word when you want it.

   A drawing on paper can be shown to the camera instead (js/camera.js): what
   it reads is drawn on the pad, so the rest does not know the difference. */
import { Classifier, Detector, MODELS, onHub } from "./model.js";
import { ko, eul, hasBatchim } from "./names.js";
import { CATEGORIES, CATEGORY, HARD, NO_WORD, CONFUSE } from "./words.js";
import { PaperCam } from "./camera.js";

const PEN_SECONDS = 20;
const CAM_SECONDS = 30;      // drawing on paper and holding it up takes longer
const CAM_EVERY = 300;       // ms between camera reads
const HIT = 0.3;             // one word: the AI says it when it is its first guess at least this sure
const SAY = 0.1;             // a first guess below this is not said at all
/* several words, per detector (measured on pad-like canvases, 4 drawings, pen 16):
   FOUND: a box of a word's class at least this sure finds it (found 0.942 of
   the 100's at 0.5; 0.902 of the 345's at 0.4, which are less sure of each);
   OTHER: a box of something not asked for is shown from this sure (about 0.5
   such boxes a drawing) */
const FOUND = { det100: 0.5, det345: 0.4 };
const OTHER = { det100: 0.6, det345: 0.7 };
const EVERY = 280;           // ms between guesses while drawing
const EVERY_MANY = 400;
const IDLE = 2000;           // after the AI has it: the round ends when the pen rests this long
const PAD = 640;
const LINE = Math.round(PAD * 0.042);        // one drawing filling the pad, as easydetect's try page draws
const LINE_MANY = Math.round(PAD * 0.025);   // several small ones: the detector's canvases had thinner lines
const PREFS = "easydraw.prefs.v2";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => `${Math.round(p * 100)}%`;
const listKo = (ws) => ws.map(ko).join(", ");

/* ---------------------------------------------------------------- settings */

const P = { mode: "one", set: "100", k: 3, topic: "all", rounds: 10, timed: true, scored: true, hard: false, sound: false };

function loadPrefs() {
  try {
    const saved = JSON.parse(localStorage.getItem(PREFS) || "null");
    if (saved) Object.assign(P, saved);
    else {   // the earlier settings, kept
      const r = Number(localStorage.getItem("easydraw.rounds")); if ([6, 10, 20].includes(r)) P.rounds = r;
      if (localStorage.getItem("easydraw.timed") === "0") P.timed = false;
      P.sound = localStorage.getItem("easydraw.sound") === "1";
    }
  } catch {}
  if (!["one", "many"].includes(P.mode)) P.mode = "one";
  if (!["100", "345"].includes(P.set)) P.set = "100";
  if (![2, 3, 4, 5].includes(P.k)) P.k = 3;
  if (![0, 6, 10, 20].includes(P.rounds)) P.rounds = 10;
}
function savePrefs() { try { localStorage.setItem(PREFS, JSON.stringify(P)); } catch {} }

/* ---------------------------------------------------------------- models */

const M = { 100: null, 345: null, det100: null, det345: null };
const loading = {};
const ALL345 = Object.keys(CATEGORY).sort();

/** The model this mode needs, loaded once (the progress on the start card). */
function ensure(key) {
  if (M[key]) return Promise.resolve(M[key]);
  if (!loading[key]) {
    const mb = (n) => (n / 1048576).toFixed(1);
    const progress = (done, total) => {
      if (total) {
        $("loadBar").style.width = `${Math.round((done / total) * 100)}%`;
        $("loadText").textContent = `AI 모델 내려받는 중… ${mb(done)} / ${mb(total)} MB`;
      } else $("loadText").textContent = `AI 모델 내려받는 중… ${mb(done)} MB`;
    };
    $("loadBar").style.width = "0";
    loading[key] = (String(key).startsWith("det") ? Detector.load(progress, MODELS[key]) : Classifier.load(progress, MODELS[key]))
      .then((m) => { M[key] = m; return m; })
      .finally(() => { delete loading[key]; });
  }
  return loading[key];
}
/** the 345 detector: on the hub yet? (asked once at the start) */
let DET345 = false;
/** the set in use: several words with the 345 wait for its detector */
const setNow = () => (P.mode === "many" && !DET345 ? "100" : P.set);
const need = () => (P.mode === "many" ? `det${setNow()}` : P.set);
/** the things the words come from (and, of the 345 detector's, only those it names) */
const known = () => {
  if (setNow() === "100") return M[100]?.names || [];
  const d = P.mode === "many" && M.det345;
  return d ? ALL345.filter((w) => d.names.includes(w)) : ALL345;
};

/* ---------------------------------------------------------------- state */

const S = {
  words: [],        // each round's words (one, or several)
  bag: [], first: null,
  round: 0, score: 0,
  results: [],      // {words, ok, found, time, points, top, img, why}
  state: "intro",   // intro | words | ready | draw | done | end
  t0: 0, left: 0, tick: 0, seconds: PEN_SECONDS,
  last: null, drawn: false, busy: false, again: false, at: 0,
  trail: [], top: null, won: false, hit: 0, touched: 0,
  found: {}, best: {}, dets: [],
  cam: null, camTimer: 0, ink: 0,
};
const many = () => P.mode === "many";
const endless = () => P.rounds === 0;
const word = () => S.words[S.round] || [];

/* ---------------------------------------------------------------- screens */

function show(name) {
  for (const id of ["intro", "words", "ready", "done", "results", "game"]) $(id).hidden = true;
  $(name).hidden = false;
  $("hud").hidden = name === "intro" || name === "words";
  window.scrollTo(0, 0);
}

/* the score, out of 100: each round 0-100 (got it: 50, and up to 50 more
   the sooner it was; several words found only in part: up to 40 for the
   share found), the game the average of its rounds so far */
function roundPoints(time) { return Math.round(50 + 50 * Math.max(0, S.seconds - time) / S.seconds); }
function average() {
  const n = S.results.length;
  return n ? Math.round(S.results.reduce((a, r) => a + r.points, 0) / n) : 0;
}

function hud() {
  $("round").textContent = endless() ? `${S.round + 1}번째` : `${Math.min(S.round + 1, P.rounds)} / ${P.rounds}`;
  S.score = average();
  $("scoreLabel").textContent = P.scored ? "점수" : "맞힘";
  $("score").textContent = P.scored ? S.score : S.results.filter((r) => r.ok).length;
}

let toastTimer;
function toast(s) {
  const e = $("toast"); e.textContent = s; e.classList.add("on");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => e.classList.remove("on"), 3200);
}

/* ---------------------------------------------------------------- the AI's voice */

function speak(text) {
  if (!P.sound || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text.replace(/…/g, ","));
  u.lang = "ko-KR"; u.rate = 1.1;
  speechSynthesis.speak(u);
}

function setSound(on) {
  P.sound = on; savePrefs();
  $("sound").setAttribute("aria-pressed", String(on));
  $("soundLabel").textContent = on ? "소리 켜짐" : "소리 꺼짐";
  if (!on && "speechSynthesis" in window) speechSynthesis.cancel();
}

/* what the AI says. One word: its guesses so far, "음… 달팽이? 나비? 아,
   고양이!". Several: what it has found and what it has not */
function bubble() {
  const ws = word();
  if (many()) {
    const got = ws.filter((w) => S.found[w]), not = ws.filter((w) => !S.found[w]);
    if (!S.drawn && !got.length) { $("bubble").textContent = "그림을 기다리고 있어요…"; return; }
    if (!not.length) { $("bubble").innerHTML = `<span class="hit">${esc(listKo(got))}, 다 찾았어요!</span>`; return; }
    if (!got.length) { $("bubble").textContent = "음… 아직 아무것도 못 찾았어요."; return; }
    const g = listKo(got), n = listKo(not);
    $("bubble").textContent = `${g}${hasBatchim(g) ? "을" : "를"} 찾았어요! ${n}${hasBatchim(n) ? "은" : "는"} 아직 안 보여요.`;
    return;
  }
  const w = ko(ws[0]);
  if (S.won) {
    const before = S.trail.filter((x) => x !== w).slice(-2).map((x) => `${esc(x)}?`);
    $("bubble").innerHTML = (before.length ? `음… ${before.join(" ")} ` : "") + `<span class="hit">아, ${esc(w)}!</span>`;
    return;
  }
  if (!S.drawn) { $("bubble").textContent = "그림을 기다리고 있어요…"; return; }
  if (!S.trail.length) { $("bubble").textContent = "음… 잘 모르겠어요."; return; }
  const said = S.trail.slice(-3);
  const p = S.top?.[0]?.p ?? 0;
  const last = said[said.length - 1];
  const head = said.slice(0, -1).map((x) => `${x}?`);
  const tail = p >= 0.7 ? `${last} 같아요!` : p >= 0.35 ? `${last}인가요?` : `${last}?`;
  $("bubble").textContent = `음… ${[...head, tail].join(" ")}`;
}

function drawTop(top) {
  if (many()) {
    $("top").innerHTML = word().map((w) => {
      const p = S.best[w] || 0, ok = !!S.found[w];
      return `<li class="${ok ? "target" : "dim"}" style="--p:${(p * 100).toFixed(1)}%"><b>${ok ? "✓ " : ""}${esc(ko(w))}</b><span class="num">${p ? pct(p) : "—"}</span><i></i></li>`;
    }).join("");
    return;
  }
  const w = word()[0];
  $("top").innerHTML = (top || []).slice(0, 3).map((g) =>
    `<li class="${g.name === w ? "target" : ""}" style="--p:${(g.p * 100).toFixed(1)}%"><b>${esc(ko(g.name))}</b><span class="num">${pct(g.p)}</span><i></i></li>`).join("");
}

function drawTargets() {
  $("targets").innerHTML = word().map((w) => `<span class="tg${S.found[w] ? " ok" : ""}">${S.found[w] ? "✓ " : ""}${esc(ko(w))}</span>`).join("");
}

/** "AI가 케이크와 자주 헷갈리는 그림: 생일 케이크, 온수 욕조" */
function mixText(w, set = setNow()) {
  const m = (CONFUSE[set] || {})[w];
  if (!m || !m.length) return "";
  const k = ko(w);
  return `AI가 ${k}${hasBatchim(k) ? "과" : "와"} 자주 헷갈리는 그림: ${m.map(ko).join(", ")}`;
}

/* ---------------------------------------------------------------- the pad */

const pad = $("pad");
const ink = pad.getContext("2d", { willReadFrequently: true });
const over = $("boxes").getContext("2d");

function clearPad() {
  ink.fillStyle = "#fff"; ink.fillRect(0, 0, PAD, PAD);
  over.clearRect(0, 0, PAD, PAD);
  S.drawn = false; S.trail = []; S.top = null; S.dets = [];
  if (!S.won) { S.found = {}; S.best = {}; }
  $("padHint").hidden = false;
  drawTop([]); bubble(); if (many()) drawTargets();
}

function at(e) {
  const r = pad.getBoundingClientRect();
  return { x: (e.clientX - r.left) * PAD / r.width, y: (e.clientY - r.top) * PAD / r.height };
}

function line(a, b) {
  ink.strokeStyle = "#000"; ink.lineWidth = many() ? LINE_MANY : LINE; ink.lineCap = "round"; ink.lineJoin = "round";
  ink.beginPath(); ink.moveTo(a.x, a.y); ink.lineTo(b.x, b.y); ink.stroke();
}

pad.addEventListener("pointerdown", (e) => {
  if (S.state !== "draw" || camOn()) return;
  e.preventDefault(); pad.setPointerCapture(e.pointerId);
  const p = at(e); S.last = p; S.touched = performance.now(); line(p, { x: p.x + 0.01, y: p.y });
  S.drawn = true; $("padHint").hidden = true;
});
pad.addEventListener("pointermove", (e) => {
  if (S.state !== "draw" || !S.last) return;
  const p = at(e); line(S.last, p); S.last = p; S.touched = performance.now();
  if (performance.now() - S.at > (many() ? EVERY_MANY : EVERY)) think();
});
const up = () => { if (!S.last) return; S.last = null; S.touched = performance.now(); if (S.state === "draw") think(); };
pad.addEventListener("pointerup", up);
pad.addEventListener("pointercancel", up);

/* the detector's boxes over the pad: the words found in green, other
   things it is sure of in grey */
function drawBoxes() {
  over.clearRect(0, 0, PAD, PAD);
  const ws = word();
  for (const d of S.dets) {
    const mine = ws.includes(d.name);
    if (mine ? d.score < FOUND[need()] : d.score < OTHER[need()]) continue;
    const [x0, y0, x1, y1] = d.box, colour = mine ? "#2E9E6A" : "#8A93A3";
    over.lineWidth = mine ? 5 : 3; over.strokeStyle = colour;
    over.setLineDash(mine ? [] : [10, 8]);
    over.strokeRect(x0, y0, x1 - x0, y1 - y0);
    over.setLineDash([]);
    const label = `${ko(d.name)} ${pct(d.score)}`;
    over.font = "800 22px Pretendard Variable, Pretendard, sans-serif";
    const w = over.measureText(label).width + 14, y = y0 >= 30 ? y0 - 30 : y1;
    over.fillStyle = colour; over.fillRect(x0, y, w, 30);
    over.fillStyle = "#fff"; over.fillText(label, x0 + 7, y + 22);
  }
}

/* ---------------------------------------------------------------- guessing */

async function think() {
  if (S.state !== "draw") return;
  if (S.busy) { S.again = true; return; }
  S.busy = true; S.at = performance.now();
  const round = S.round;
  $("game").classList.add("thinking");
  try {
    if (many()) await thinkMany(round); else await thinkOne(round);
  } catch (e) {
    console.error(e); toast(`AI가 그림을 읽지 못했어요: ${e.message || e}`);
  } finally {
    S.busy = false; $("game").classList.remove("thinking");
    if (S.again && S.state === "draw" && S.round === round) { S.again = false; think(); }
  }
}

async function thinkOne(round) {
  const top = await M[P.set].guess(pad, 5);
  if (S.state !== "draw" || S.round !== round) return;
  S.top = top;
  drawTop(top);
  if (!top) { bubble(); return; }
  const best = top[0], w = word()[0];
  if (S.won) return;                      // it has it: the drawing goes on, the bubble stays
  if (best.name === w && best.p >= HIT) { gotIt(); return; }
  const name = ko(best.name);
  if (best.p >= SAY && S.trail[S.trail.length - 1] !== name) {
    S.trail = S.trail.filter((x) => x !== name);   // said again: moved to the end, not repeated
    S.trail.push(name);
    speak(`${name}?`);
  }
  bubble();
}

function noteFound(dets) {
  const ws = word(), now = (performance.now() - S.t0) / 1000;
  const fresh = [];
  for (const w of ws) {
    const b = Math.max(0, ...dets.filter((d) => d.name === w).map((d) => d.score));
    S.best[w] = Math.max(b, S.found[w] ? S.best[w] || 0 : 0);
    if (b >= FOUND[need()] && !S.found[w]) { S.found[w] = now; fresh.push(w); }
  }
  return fresh;
}

async function thinkMany(round) {
  const dets = await M[need()].find(pad, 0.3);
  if (S.state !== "draw" || S.round !== round) return;
  S.dets = dets || [];
  const fresh = noteFound(S.dets);
  drawBoxes(); drawTargets(); drawTop(); bubble();
  if (fresh.length && !S.won) speak(`${listKo(fresh)}!`);
  if (!S.won && word().every((w) => S.found[w])) gotIt();
}

/* ---------------------------------------------------------------- words */

function shuffle(a) {
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

/** the words a game draws from: the topic's, less those never given, and of
    the 345 less the hard ones unless asked for */
function pool(topic = P.topic) {
  return known().filter((w) => !NO_WORD.has(w)
    && (topic === "all" || CATEGORY[w] === topic)
    && !(setNow() === "345" && !P.hard && HARD.has(w)));
}

/** round ``r``'s words, made when first needed: from a shuffled bag, refilled
    when empty, never twice in one round */
function wordsFor(r) {
  if (S.words[r]) return S.words[r];
  const k = many() ? P.k : 1, all = pool(), ws = [];
  if (r === 0 && S.first && all.concat(known()).includes(S.first)) ws.push(S.first);
  let guard = 0;
  while (ws.length < k && guard++ < 1000) {
    if (!S.bag.length) S.bag = shuffle(all.slice());
    const w = S.bag.pop();
    if (!ws.includes(w)) ws.push(w);
  }
  S.words[r] = ws;
  return ws;
}

/* ---------------------------------------------------------------- rounds */

async function startGame(first = null) {
  const b = $("start");
  b.disabled = true; b.textContent = "AI 준비 중…";
  try {
    await ensure(100);            // the word lists come from it
    await ensure(need());
    $("loadBar").style.width = "100%";
    S.first = first;
    newGame();
  } catch (e) {
    console.error(e);
    toast(`AI 모델을 불러오지 못했어요: ${e.message || e}`);
    show("intro");
  } finally {
    b.disabled = false; b.textContent = "시작";
    syncUI();
  }
}

function newGame() {
  S.words = []; S.bag = []; S.round = 0; S.score = 0; S.results = [];
  $("game").classList.toggle("many", many());
  $("game").classList.toggle("untimed", !P.timed);
  $("targets").hidden = !many();
  $("topLabel").textContent = many() ? "찾은 것" : (P.set === "345" ? "AI의 생각 (345가지 중)" : "AI의 생각");
  $("stop").hidden = !endless();
  ready();
}

let countTimer = 0;
function ready() {
  S.state = "ready";
  const ws = wordsFor(S.round), names = ws.map(ko);
  $("readyRound").textContent = endless() ? `${S.round + 1}번째` : `${S.round + 1} / ${P.rounds}`;
  if (many()) {
    $("readyWord").textContent = names.join(" · ");
    $("readySub").textContent = "한 그림에 모두 그려 보세요";
    $("readyWord").classList.add("several");
  } else {
    $("readyWord").textContent = names[0];
    $("readySub").textContent = `${eul(names[0]).slice(names[0].length)} 그려 보세요`;
    $("readyWord").classList.remove("several");
  }
  hud(); show("ready");
  let n = 3; $("count").textContent = n;
  clearInterval(countTimer);
  countTimer = setInterval(() => { n -= 1; if (n <= 0) begin(); else $("count").textContent = n; }, 1000);
  speak(many() ? `${names.join(", ")}${hasBatchim(names[names.length - 1]) ? "을" : "를"} 한 그림에 그려 보세요` : `${eul(names[0])} 그려 보세요`);
}

function seconds() {
  const cam = camOn();
  return many() ? 10 + 12 * P.k + (cam ? 10 : 0) : (cam ? CAM_SECONDS : PEN_SECONDS);
}

function begin() {
  if (S.state !== "ready") return;
  clearInterval(countTimer);
  S.state = "draw"; S.won = false; S.hit = 0; S.busy = false; S.again = false; S.last = null;
  S.found = {}; S.best = {}; S.dets = [];
  $("skip").textContent = "넘어가기"; $("hitHint").hidden = true; $("mix").hidden = true;
  const names = word().map(ko);
  $("prompt").innerHTML = many()
    ? `<b>${esc(names.join(", "))}</b>${hasBatchim(names[names.length - 1]) ? "을" : "를"} 한 그림에 그려 보세요`
    : `<b>${esc(eul(names[0]))}</b> 그려 보세요`;
  $("game").classList.remove("won");
  clearPad(); show("game");
  S.seconds = seconds();
  $("secs").textContent = P.timed ? S.seconds : "0초";
  $("secs").classList.remove("low");
  S.t0 = performance.now(); S.left = S.seconds; S.ink = 0; S.touched = performance.now();
  cancelAnimationFrame(S.tick); S.tick = requestAnimationFrame(clock);
}

function clock() {
  if (S.state !== "draw") return;
  if (!P.timed) {   // no clock: the seconds count up, nobody runs out of time
    $("secs").textContent = `${Math.floor((performance.now() - S.t0) / 1000)}초`;
    if (S.won && !S.last && performance.now() - S.touched > IDLE) { complete(); return; }
    S.tick = requestAnimationFrame(clock);
    return;
  }
  const left = Math.max(0, S.seconds - (performance.now() - S.t0) / 1000);
  S.left = left;
  const low = left <= 5;
  $("timerBar").style.transform = `scaleX(${left / S.seconds})`;
  $("timerBar").classList.toggle("low", low);
  $("secs").textContent = Math.ceil(left);
  $("secs").classList.toggle("low", low);
  if (left <= 0) { if (S.won) complete(); else lose("time"); return; }
  // got it, and the pen has rested a moment: the drawing is done
  if (S.won && !S.last && performance.now() - S.touched > IDLE) { complete(); return; }
  S.tick = requestAnimationFrame(clock);
}

/** the pad as it looks, boxes and all */
function snapshot() {
  const c = Object.assign(document.createElement("canvas"), { width: PAD, height: PAD });
  const g = c.getContext("2d"); g.drawImage(pad, 0, 0); if (many()) g.drawImage($("boxes"), 0, 0);
  return c.toDataURL("image/png");
}

/* the AI has it (several words: all of them): said at once and timed, but
   the round goes on so the drawing can be finished; it ends when the pen
   rests (IDLE), on "다 그렸어요" or when the time is up */
function gotIt() {
  if (S.state !== "draw" || S.won) return;
  S.won = true;
  const took = (performance.now() - S.t0) / 1000;
  S.hit = P.timed ? Math.min(S.seconds, took) : took;
  S.touched = performance.now();
  $("game").classList.add("won");
  $("skip").textContent = "다 그렸어요";
  $("hitHint").hidden = false;
  bubble();
  if (!many()) {
    const m = mixText(word()[0]);
    $("mix").textContent = m; $("mix").hidden = !m;
  }
  speak(many() ? "다 찾았어요!" : `아, ${ko(word()[0])}!`);
}

function complete() {
  if (S.state !== "draw" || !S.won) return;
  S.state = "done";
  cancelAnimationFrame(S.tick);
  const time = S.hit, points = P.scored ? roundPoints(time) : 0, ws = word();
  S.results.push({ words: ws, ok: true, found: ws.length, time, points, top: S.top, img: snapshot(), set: setNow(), many: many() });
  hud();
  finish(true, time, points);
}

async function lose(why) {
  if (S.state !== "draw") return;
  S.state = "done";
  cancelAnimationFrame(S.tick);
  const ws = word();
  // one last look at the finished drawing
  if (many()) {
    try { if (S.drawn) { S.dets = (await M[need()].find(pad, 0.3)) || []; noteFound(S.dets); drawBoxes(); } } catch {}
    const found = ws.filter((w) => S.found[w]).length;
    if (found === ws.length && why === "time") { S.state = "draw"; gotIt(); complete(); return; }
    const points = P.scored ? Math.round(40 * found / ws.length) : 0;
    S.results.push({ words: ws, ok: false, found, time: (performance.now() - S.t0) / 1000, points, top: null, img: snapshot(), why, set: setNow(), many: true });
    hud();
    finish(false, 0, points, null, why);
    return;
  }
  let top = S.top;
  try { if (S.drawn) top = await M[P.set].guess(pad, 5); } catch {}
  const w = ws[0];
  if (top && top[0].name === w && top[0].p >= HIT && why === "time") {
    S.state = "draw"; S.top = top; gotIt(); complete(); return;   // got it at the bell
  }
  S.results.push({ words: ws, ok: false, found: 0, time: (performance.now() - S.t0) / 1000, points: 0, top, img: snapshot(), why, set: setNow() });
  hud();
  finish(false, 0, 0, top, why);
}

let autoTimer = 0;
function finish(ok, time, points, top = null, why = "") {
  const r = S.results[S.results.length - 1], ws = r.words, names = ws.map(ko);
  $("done").classList.toggle("fail", !ok);
  $("doneImg").src = r.img;
  $("doneImg").alt = `${names.join(", ")} 그림`;
  const pts = P.scored ? ` 이번 판 ${points}점` : "";
  let mix = "";
  if (many()) {
    if (ok) {
      $("doneTitle").textContent = "모두 찾았어요!";
      $("doneText").textContent = `AI가 ${time.toFixed(1)}초 만에 ${names.length}개를 모두 찾았어요.${pts}`;
    } else {
      $("doneTitle").textContent = r.found ? `${r.found} / ${ws.length} 찾았어요` : (why === "skip" ? "넘어갔어요" : "시간 끝!");
      const not = ws.filter((w) => !S.found[w]).map(ko);
      $("doneText").textContent = (not.length ? `AI가 찾지 못한 그림: ${not.join(", ")}.` : "") + pts;
    }
    speak(ok ? "다 찾았어요" : "다음에 다시 해 봐요");
  } else if (ok) {
    $("doneTitle").textContent = "맞혔어요!";
    $("doneText").textContent = `AI가 ${time.toFixed(1)}초 만에 ${eul(names[0])} 알아봤어요.${pts}`;
    mix = mixText(ws[0]);
  } else {
    $("doneTitle").textContent = why === "skip" ? "넘어갔어요" : "시간 끝!";
    const guess = top && top[0] ? ko(top[0].name) : null;
    $("doneText").textContent = guess
      ? `AI는 이 그림을 '${guess}'${hasBatchim(guess) ? "이라고" : "라고"} 생각했어요.`
      : "AI가 아직 그림을 보지 못했어요.";
    mix = mixText(ws[0]);
    speak(guess ? `${guess}인 줄 알았어요` : "다음에 다시 해 봐요");
  }
  $("doneMix").textContent = mix; $("doneMix").hidden = !mix;
  const last = !endless() && S.round === P.rounds - 1;
  $("nextBtn").textContent = last ? "결과 보기" : "다음 그림";
  $("endBtn").hidden = !endless();
  show("done");
  // with the clock on, it goes on by itself after a moment
  const bar = $("autoBar"), wait = 3500, t0 = performance.now();
  cancelAnimationFrame(autoTimer);
  $("done").querySelector(".auto").hidden = !P.timed;
  if (!P.timed) return;
  const step = () => {
    if (S.state !== "done") return;
    const k = Math.min(1, (performance.now() - t0) / wait);
    bar.style.width = `${k * 100}%`;
    if (k >= 1) next(); else autoTimer = requestAnimationFrame(step);
  };
  autoTimer = requestAnimationFrame(step);
}

function next() {
  if (S.state !== "done") return;
  cancelAnimationFrame(autoTimer);
  S.round += 1;
  if (!endless() && S.round >= P.rounds) end(); else ready();
}

/** stop now (no end set): a round the AI already had counts, one going on does not */
function stopNow() {
  clearInterval(countTimer); cancelAnimationFrame(autoTimer);
  if (S.state === "draw" && S.won) { complete(); }
  cancelAnimationFrame(S.tick);
  end();
}

/* ---------------------------------------------------------------- the end */

function tile(r, big = false) {
  const names = r.words.map(ko), label = names.join(", ");
  const status = r.ok
    ? `${r.time.toFixed(1)}초${P.scored ? ` · ${r.points}점` : ""}`
    : (r.many ? `${r.found} / ${r.words.length} 찾음` : (r.why === "skip" ? "넘어감" : "못 맞힘"));
  const rows = (r.top || []).slice(0, big ? 3 : 0).map((g) =>
    `<li class="${g.name === r.words[0] ? "target" : ""}"><span>${esc(ko(g.name))}</span><span class="num">${pct(g.p)}</span></li>`).join("");
  const guesses = rows ? `<p class="small think">AI의 생각</p><ul>${rows}</ul>` : "";
  const mix = big && !r.many ? mixText(r.words[0], r.set) : "";
  return `<figure class="tile ${r.ok ? "ok" : "no"}"><img src="${r.img}" alt="${esc(label)} 그림"><figcaption><div class="w"><span>${esc(label)}</span><small>${status}</small></div>${guesses}${mix ? `<p class="small tmix">${esc(mix)}</p>` : ""}</figcaption></figure>`;
}

function end() {
  S.state = "end";
  camStop();
  const n = S.results.length, hits = S.results.filter((r) => r.ok).length;
  S.score = average();
  if (P.scored) { $("finalScore").textContent = S.score; $("finalOutof").textContent = "점 / 100"; }
  else { $("finalScore").textContent = hits; $("finalOutof").textContent = ` / ${n} 맞힘`; }
  if (many()) {
    const f = S.results.reduce((a, r) => a + r.found, 0), all = S.results.reduce((a, r) => a + r.words.length, 0);
    $("finalText").textContent = `${n}판 중 ${hits}판에서 모두 찾았어요. 찾은 그림은 ${all}개 중 ${f}개예요.`;
  } else {
    $("finalText").textContent = n ? `${n}개 중 ${hits}개를 AI가 맞혔어요.` : "그린 그림이 없어요.";
  }
  const missed = S.results.filter((r) => !r.ok && !r.many && r.top && r.top.length);   // a blank pad confused nobody
  $("confusedWrap").hidden = !missed.length;
  $("confused").innerHTML = missed.map((r) => tile(r, true)).join("");
  $("all").innerHTML = S.results.map((r) => tile(r)).join("");
  hud(); $("round").textContent = "끝"; show("results");
  speak(P.scored ? `${S.score}점! ${n}개 중 ${hits}개를 맞혔어요` : `${n}개 중 ${hits}개를 맞혔어요`);
}

/* ---------------------------------------------------------------- the camera */

const camOn = () => !!S.cam?.on;

function camLook() {
  if (!camOn() || S.state !== "draw") return;
  const got = S.cam.read(pad, many() ? LINE_MANY / PAD : 0);
  const was = S.ink; S.ink = got;
  S.drawn = got > 0; $("padHint").hidden = S.drawn;
  // the drawing changed (more lines, another sheet): as a pen stroke would
  if (Math.abs(got - was) > 0.04 * Math.max(got, was, 1)) S.touched = performance.now();
  if (S.drawn) think();
  else if (was) { S.top = null; S.dets = []; over.clearRect(0, 0, PAD, PAD); drawTop([]); bubble(); }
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
  $("hitHint").innerHTML = "더 그려도 돼요. 다 그렸으면 그대로 잠깐 비추고 있거나 <b>다 그렸어요</b>를 누르세요.";
  clearInterval(S.camTimer); S.camTimer = setInterval(camLook, CAM_EVERY);
  if (S.state === "draw") { clearPad(); S.seconds = seconds(); }
  toast(P.timed ? `종이에 그리고 카메라 네모 안에 비춰 주세요. 카메라로 할 때는 한 판에 ${seconds()}초예요.`
    : "종이에 그리고 카메라 네모 안에 비춰 주세요.");
}

function camStop() {
  clearInterval(S.camTimer); S.camTimer = 0;
  S.cam?.stop();
  document.body.classList.remove("camera");
  $("camBtn").setAttribute("aria-pressed", "false"); $("camBtn").textContent = "카메라로";
  $("padHint").textContent = "여기에 마우스나 손가락으로 그려 보세요";
  $("hitHint").innerHTML = "더 그려도 돼요. 다 그렸으면 펜을 떼고 잠깐 기다리거나 <b>다 그렸어요</b>를 누르세요.";
}

/* ---------------------------------------------------------------- the start card */

function setSeg(id, value) {
  for (const b of $(id).querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.v === String(value)));
}

function syncUI() {
  setSeg("mode", P.mode); setSeg("set", setNow()); setSeg("k", P.k); setSeg("rounds", P.rounds);
  setSeg("limit", P.timed ? 1 : 0); setSeg("scored", P.scored ? 1 : 0); setSeg("hard", P.hard ? 1 : 0);
  $("kRow").hidden = !many();
  const b345 = $("set").querySelector('[data-v="345"]');
  b345.disabled = many() && !DET345;
  b345.textContent = b345.disabled ? "345가지 (준비 중)" : "345가지";
  b345.title = b345.disabled ? "여러 개 한 번에 찾는 345가지 AI는 아직 준비 중이에요" : "";
  const hardOn = setNow() === "345";
  $("hardRow").hidden = !hardOn; $("hardNote").hidden = !hardOn;

  // topics, with how many words each has here
  const k = many() ? P.k : 1;
  const counts = Object.fromEntries(CATEGORIES.map((c) => [c.id, pool(c.id).length]));
  if (P.topic !== "all" && (counts[P.topic] || 0) < k) P.topic = "all";
  $("topic").innerHTML = `<option value="all">전체 (${pool("all").length})</option>` + CATEGORIES.map((c) =>
    `<option value="${c.id}"${counts[c.id] < k ? " disabled" : ""}>${esc(c.label)} (${counts[c.id]})</option>`).join("");
  $("topic").value = P.topic;

  $("moreSum").textContent = [endless() ? "끝없이" : `${P.rounds}판`, P.timed ? "시간 제한 있음" : "시간 제한 없음",
    P.scored ? "점수 있음" : "점수 없음"].join(" · ");
  const time = P.timed ? (many() ? `<b>${10 + 12 * P.k}초</b> 안에` : "<b>20초</b> 안에") : "<b>시간 제한 없이</b>";
  $("introText").innerHTML = many()
    ? `제시어 <b>${P.k}개</b>를 ${time} 한 그림에 모두 그려 보세요. AI가 <b>${setNow()}가지</b> 중에서 그림 속 것을 하나씩 찾아 <b>상자</b>로 표시해요.<br>종이에 그려서 <b>카메라</b>에 비춰도 돼요.`
    : `제시어를 보고 ${time} 그려 보세요. 그리는 동안 AI가 <b>${P.set}가지</b> 중에서 계속 맞혀 봅니다.<br>종이에 그려서 <b>카메라</b>에 비춰도 돼요.`;
  $("introText").innerHTML += P.scored ? " AI가 빨리 맞힐수록 점수가 높아요(100점 만점)." : "";

  const key = need();
  if (M[100] && !loading[key]) {
    $("loadText").textContent = M[key]
      ? `준비 완료! AI가 ${M[key].names.length}가지 그림을 ${key.startsWith("det") ? "찾아요" : "알아요"}.`
      : `시작하면 이 AI 모델${MODELS[key].mb ? `(약 ${MODELS[key].mb} MB)` : ""}을 한 번 내려받아요.`;
    $("loadBar").style.width = M[key] ? "100%" : "0";
  }
  $("listBtn").disabled = !M[100];
  $("wordsTitle").textContent = `AI가 아는 그림 ${known().length}가지`;
}

function choose(id, key, cast) {
  $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    P[key] = cast(b.dataset.v); savePrefs(); syncUI();
  });
}
choose("mode", "mode", String);
$("set").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b || b.disabled) return;
  P.set = b.dataset.v; savePrefs(); syncUI();
});
choose("k", "k", Number);
choose("rounds", "rounds", Number);
choose("limit", "timed", (v) => v === "1");
choose("scored", "scored", (v) => v === "1");
choose("hard", "hard", (v) => v === "1");
$("topic").addEventListener("change", () => { P.topic = $("topic").value; savePrefs(); syncUI(); });

/* every word the AI knows, by topic; one picked is drawn first */
function openWords() {
  const all = known();
  const hardShown = setNow() === "345";
  $("wordsNote").textContent = hardShown
    ? "눌러서 그 그림부터 그려 볼 수 있어요. 점선은 AI도 자주 헷갈리는 그림이에요."
    : "눌러서 그 그림부터 그려 볼 수 있어요.";
  $("wordsBody").innerHTML = CATEGORIES.map((c) => {
    const ws = all.filter((w) => CATEGORY[w] === c.id).sort((a, b) => ko(a).localeCompare(ko(b), "ko"));
    if (!ws.length) return "";
    return `<h3>${esc(c.label)} <small>${ws.length}</small></h3><div class="wl">${ws.map((w) =>
      `<button type="button" class="w${hardShown && HARD.has(w) ? " hard" : ""}" data-w="${esc(w)}"${NO_WORD.has(w) ? " disabled" : ""}>${esc(ko(w))}</button>`).join("")}</div>`;
  }).join("");
  S.state = "words"; show("words");
}
$("listBtn").addEventListener("click", openWords);
$("wordsClose").addEventListener("click", () => { S.state = "intro"; show("intro"); });
$("wordsBody").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-w]"); if (!b || b.disabled) return;
  show("intro"); startGame(b.dataset.w);
});

/* ---------------------------------------------------------------- wiring */

$("camBtn").addEventListener("click", () => { if (camOn()) { camStop(); clearPad(); } else camStart(); });
document.addEventListener("visibilitychange", () => { if (document.hidden && camOn()) camStop(); });

$("start").addEventListener("click", () => startGame());
$("count").addEventListener("click", begin);
$("clear").addEventListener("click", () => { if (S.state === "draw") clearPad(); });
$("skip").addEventListener("click", () => { if (S.won) complete(); else lose("skip"); });
$("stop").addEventListener("click", stopNow);
$("nextBtn").addEventListener("click", next);
$("endBtn").addEventListener("click", stopNow);
$("again").addEventListener("click", () => { S.first = null; newGame(); });
$("toIntro").addEventListener("click", () => { S.state = "intro"; syncUI(); show("intro"); });
$("sound").addEventListener("click", () => { setSound(!P.sound); if (P.sound) speak("소리를 켰어요"); });
document.addEventListener("keydown", (e) => {
  if (e.target.closest && e.target.closest("select, summary")) return;
  if (e.key === "Enter" || e.key === " ") {
    if (S.state === "ready") { e.preventDefault(); begin(); }
    else if (S.state === "done") { e.preventDefault(); next(); }
    else if (S.state === "draw" && S.won && e.key === "Enter") { e.preventDefault(); complete(); }
  }
});

loadPrefs();
setSound(P.sound);
if (!("speechSynthesis" in window)) $("sound").hidden = true;
ink.fillStyle = "#fff"; ink.fillRect(0, 0, PAD, PAD);
syncUI();
show("intro");
onHub(MODELS.det345).then((on) => { DET345 = on; syncUI(); });

(async () => {
  try {
    const m = await ensure(100);
    // a first run so the first guess in the game is quick
    const blank = Object.assign(document.createElement("canvas"), { width: 64, height: 64 });
    const g = blank.getContext("2d"); g.fillStyle = "#fff"; g.fillRect(0, 0, 64, 64); g.fillStyle = "#000"; g.fillRect(20, 20, 24, 24);
    await m.guess(blank, 1);
    $("start").disabled = false; $("start").textContent = "시작";
    syncUI();
    $("start").focus();
  } catch (e) {
    console.error(e);
    $("start").textContent = "다시 불러오기"; $("start").disabled = false;
    $("start").onclick = () => location.reload();
    $("loadText").textContent = `AI 모델을 불러오지 못했어요: ${e.message || e}`;
  }
})();
