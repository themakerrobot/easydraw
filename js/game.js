// Apache-2.0
/* easydraw: a word to draw, 20 seconds, and an AI that guesses as you draw.
   Six, ten or twenty rounds (ten unless chosen), the clock on or off; the score counts how quickly the AI got each one, and the end
   shows the drawings it mistook for something else. A drawing on paper can
   be shown to the camera instead (js/camera.js): what it reads is drawn on
   the pad, so the rest of the game does not know the difference. */
import { Classifier } from "./model.js";
import { ko, eul, hasBatchim } from "./names.js";
import { PaperCam } from "./camera.js";

const CHOICES = [6, 10, 20];   // rounds in a game, picked on the start card
let ROUNDS = 10;
const PEN_SECONDS = 20;
const CAM_SECONDS = 30;   // drawing on paper and holding it up takes longer
const CAM_EVERY = 300;    // ms between camera reads
let SECONDS = PEN_SECONDS;   // with the clock off, still the yardstick of the score
let TIMED = true;            // off: no time's up, the round ends when the AI has it or on 넘어가기
const HIT = 0.3;          // the AI says it when the word is its first guess at least this sure
const SAY = 0.1;          // a first guess below this is not said at all
const EVERY = 280;        // ms between guesses while drawing
const IDLE = 2000;        // after the AI has it: the round ends when the pen rests this long
const PAD = 640;
const LINE = Math.round(PAD * 0.042);   // as easydetect's try page draws

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => `${Math.round(p * 100)}%`;

const S = {
  model: null,
  words: [],        // this game's words (the model's English class names)
  round: 0,
  score: 0,
  results: [],      // {word, ok, time, top, img}
  state: "intro",   // intro | ready | draw | done | end
  t0: 0, left: SECONDS, tick: 0,
  last: null, drawn: false, busy: false, again: false, at: 0,
  trail: [], top: null, won: false, hit: 0, touched: 0,
  sound: false,
  cam: null, camTimer: 0, ink: 0,
};

/* ---------------------------------------------------------------- screens */

function show(name) {
  for (const id of ["intro", "ready", "done", "results", "game"]) $(id).hidden = true;
  $(name).hidden = false;
  $("hud").hidden = name === "intro";
  window.scrollTo(0, 0);
}

/* the score, out of 100: each round 0-100 (got it: 50, and up to 50 more
   the sooner it was), the game the average of its rounds so far */
function roundPoints(time) { return Math.round(50 + 50 * Math.max(0, SECONDS - time) / SECONDS); }
function average() {
  const n = S.results.length;
  return n ? Math.round(S.results.reduce((a, r) => a + r.points, 0) / n) : 0;
}

function hud() {
  $("round").textContent = `${Math.min(S.round + 1, ROUNDS)} / ${ROUNDS}`;
  S.score = average();
  $("score").textContent = S.score;
}

let toastTimer;
function toast(s) {
  const e = $("toast"); e.textContent = s; e.classList.add("on");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => e.classList.remove("on"), 3200);
}

/* ---------------------------------------------------------------- the AI's voice */

function speak(text) {
  if (!S.sound || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text.replace(/…/g, ","));
  u.lang = "ko-KR"; u.rate = 1.1;
  speechSynthesis.speak(u);
}

function setSound(on) {
  S.sound = on;
  $("sound").setAttribute("aria-pressed", String(on));
  $("soundLabel").textContent = on ? "소리 켜짐" : "소리 꺼짐";
  try { localStorage.setItem("easydraw.sound", on ? "1" : "0"); } catch {}
  if (!on && "speechSynthesis" in window) speechSynthesis.cancel();
}

/* what the AI says: its guesses so far, as "음… 달팽이? 나비? 아, 고양이!" */
function bubble() {
  const word = ko(S.words[S.round]);
  if (S.won) {
    const before = S.trail.filter((w) => w !== word).slice(-2).map((w) => `${esc(w)}?`);
    $("bubble").innerHTML = (before.length ? `음… ${before.join(" ")} ` : "") + `<span class="hit">아, ${esc(word)}!</span>`;
    return;
  }
  if (!S.drawn) { $("bubble").textContent = "그림을 기다리고 있어요…"; return; }
  if (!S.trail.length) { $("bubble").textContent = "음… 잘 모르겠어요."; return; }
  const said = S.trail.slice(-3);
  const p = S.top?.[0]?.p ?? 0;
  const last = said[said.length - 1];
  const head = said.slice(0, -1).map((w) => `${w}?`);
  const tail = p >= 0.7 ? `${last} 같아요!` : p >= 0.35 ? `${last}인가요?` : `${last}?`;
  $("bubble").textContent = `음… ${[...head, tail].join(" ")}`;
}

function drawTop(top) {
  const word = S.words[S.round];
  $("top").innerHTML = (top || []).slice(0, 3).map((g) =>
    `<li class="${g.name === word ? "target" : ""}" style="--p:${(g.p * 100).toFixed(1)}%"><b>${esc(ko(g.name))}</b><span class="num">${pct(g.p)}</span><i></i></li>`).join("");
}

/* ---------------------------------------------------------------- the pad */

const pad = $("pad");
const ink = pad.getContext("2d", { willReadFrequently: true });

function clearPad() {
  ink.fillStyle = "#fff"; ink.fillRect(0, 0, PAD, PAD);
  S.drawn = false; S.trail = []; S.top = null;
  $("padHint").hidden = false;
  drawTop([]); bubble();
}

function at(e) {
  const r = pad.getBoundingClientRect();
  return { x: (e.clientX - r.left) * PAD / r.width, y: (e.clientY - r.top) * PAD / r.height };
}

function line(a, b) {
  ink.strokeStyle = "#000"; ink.lineWidth = LINE; ink.lineCap = "round"; ink.lineJoin = "round";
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
  if (performance.now() - S.at > EVERY) think();
});
const up = () => { if (!S.last) return; S.last = null; S.touched = performance.now(); if (S.state === "draw") think(); };
pad.addEventListener("pointerup", up);
pad.addEventListener("pointercancel", up);

/* ---------------------------------------------------------------- guessing */

async function think() {
  if (!S.model || S.state !== "draw") return;
  if (S.busy) { S.again = true; return; }
  S.busy = true; S.at = performance.now();
  const round = S.round;
  $("game").classList.add("thinking");
  try {
    const top = await S.model.guess(pad, 5);
    if (S.state !== "draw" || S.round !== round) return;
    S.top = top;
    drawTop(top);
    if (!top) { bubble(); return; }
    const best = top[0];
    const word = S.words[round];
    if (S.won) return;                      // it has it: the drawing goes on, the bubble stays
    if (best.name === word && best.p >= HIT) { gotIt(); return; }
    const name = ko(best.name);
    if (best.p >= SAY && S.trail[S.trail.length - 1] !== name) {
      S.trail = S.trail.filter((w) => w !== name);   // said again: moved to the end, not repeated
      S.trail.push(name);
      speak(`${name}?`);
    }
    bubble();
  } catch (e) {
    console.error(e); toast(`AI가 그림을 읽지 못했어요: ${e.message || e}`);
  } finally {
    S.busy = false; $("game").classList.remove("thinking");
    if (S.again && S.state === "draw" && S.round === round) { S.again = false; think(); }
  }
}

/* ---------------------------------------------------------------- rounds */

function shuffle(a) {
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

function newGame() {
  S.words = shuffle([...S.model.names]).slice(0, ROUNDS);
  S.round = 0; S.score = 0; S.results = [];
  ready();
}

let countTimer = 0;
function ready() {
  S.state = "ready";
  const word = ko(S.words[S.round]);
  $("readyRound").textContent = `${S.round + 1} / ${ROUNDS}`;
  $("readyWord").textContent = word;
  $("readySub").textContent = `${eul(word).slice(word.length)} 그려 보세요`;
  hud(); show("ready");
  let n = 3; $("count").textContent = n;
  clearInterval(countTimer);
  countTimer = setInterval(() => { n -= 1; if (n <= 0) begin(); else $("count").textContent = n; }, 1000);
  speak(`${eul(word)} 그려 보세요`);
}

function begin() {
  if (S.state !== "ready") return;
  clearInterval(countTimer);
  S.state = "draw"; S.won = false; S.hit = 0; S.busy = false; S.again = false; S.last = null;
  $("skip").textContent = "넘어가기"; $("hitHint").hidden = true;
  const word = ko(S.words[S.round]);
  $("prompt").innerHTML = `<b>${esc(eul(word))}</b> 그려 보세요`;
  $("game").classList.remove("won");
  clearPad(); show("game");
  SECONDS = camOn() ? CAM_SECONDS : PEN_SECONDS;
  $("secs").textContent = TIMED ? SECONDS : "0초";
  $("secs").classList.remove("low");
  S.t0 = performance.now(); S.left = SECONDS; S.ink = 0; S.touched = performance.now();
  cancelAnimationFrame(S.tick); S.tick = requestAnimationFrame(clock);
}

function clock() {
  if (S.state !== "draw") return;
  if (!TIMED) {   // no clock: the seconds count up, nobody runs out of time
    $("secs").textContent = `${Math.floor((performance.now() - S.t0) / 1000)}초`;
    if (S.won && !S.last && performance.now() - S.touched > IDLE) { complete(); return; }
    S.tick = requestAnimationFrame(clock);
    return;
  }
  const left = Math.max(0, SECONDS - (performance.now() - S.t0) / 1000);
  S.left = left;
  const low = left <= 5;
  $("timerBar").style.transform = `scaleX(${left / SECONDS})`;
  $("timerBar").classList.toggle("low", low);
  $("secs").textContent = Math.ceil(left);
  $("secs").classList.toggle("low", low);
  if (left <= 0) { if (S.won) complete(); else lose("time"); return; }
  // got it, and the pen has rested a moment: the drawing is done
  if (S.won && !S.last && performance.now() - S.touched > IDLE) { complete(); return; }
  S.tick = requestAnimationFrame(clock);
}

function snapshot() { return pad.toDataURL("image/png"); }

/* the AI has it: said at once and timed, but the round goes on so the
   drawing can be finished; it ends when the pen rests (IDLE), on "다 그렸어요"
   or when the time is up */
function gotIt() {
  if (S.state !== "draw" || S.won) return;
  S.won = true;
  const took = (performance.now() - S.t0) / 1000;
  S.hit = TIMED ? Math.min(SECONDS, took) : took;
  S.touched = performance.now();
  $("game").classList.add("won");
  $("skip").textContent = "다 그렸어요";
  $("hitHint").hidden = false;
  bubble();
  speak(`아, ${ko(S.words[S.round])}!`);
}

function complete() {
  if (S.state !== "draw" || !S.won) return;
  S.state = "done";
  cancelAnimationFrame(S.tick);
  const time = S.hit;
  const points = roundPoints(time);
  S.results.push({ word: S.words[S.round], ok: true, time, points, top: S.top, img: snapshot() });
  hud();
  finish(true, time, points);
}

async function lose(why) {
  if (S.state !== "draw") return;
  S.state = "done";
  cancelAnimationFrame(S.tick);
  // one last look at the finished drawing
  let top = S.top;
  try { if (S.drawn) top = await S.model.guess(pad, 5); } catch {}
  const word = S.words[S.round];
  if (top && top[0].name === word && top[0].p >= HIT && why === "time") {
    S.state = "draw"; S.top = top; gotIt(); complete(); return;   // got it at the bell
  }
  S.results.push({ word, ok: false, time: (performance.now() - S.t0) / 1000, points: 0, top, img: snapshot(), why });
  hud();
  finish(false, 0, 0, top, why);
}

let autoTimer = 0;
function finish(ok, time, points, top = null, why = "") {
  const word = ko(S.words[S.round]);
  $("done").classList.toggle("fail", !ok);
  $("doneImg").src = S.results[S.results.length - 1].img;
  $("doneImg").alt = `${word} 그림`;
  if (ok) {
    $("doneTitle").textContent = "맞혔어요!";
    $("doneText").textContent = `AI가 ${time.toFixed(1)}초 만에 ${eul(word)} 알아봤어요. 이번 판 ${points}점`;
  } else {
    $("doneTitle").textContent = why === "skip" ? "넘어갔어요" : "시간 끝!";
    const guess = top && top[0] ? ko(top[0].name) : null;
    $("doneText").textContent = guess
      ? `AI는 이 그림을 '${guess}'${hasBatchim(guess) ? "이라고" : "라고"} 생각했어요.`
      : "AI가 아직 그림을 보지 못했어요.";
    speak(guess ? `${guess}인 줄 알았어요` : "다음에 다시 해 봐요");
  }
  const last = S.round === ROUNDS - 1;
  $("nextBtn").textContent = last ? "결과 보기" : "다음 그림";
  show("done");
  // goes on by itself after a moment
  const bar = $("autoBar"), wait = 3500, t0 = performance.now();
  cancelAnimationFrame(autoTimer);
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
  if (S.round >= ROUNDS) end(); else ready();
}

/* ---------------------------------------------------------------- the end */

function tile(r, big = false) {
  const word = ko(r.word);
  const status = r.ok ? `${r.time.toFixed(1)}초 · ${r.points}점` : (r.why === "skip" ? "넘어감" : "못 맞힘");
  const rows = (r.top || []).slice(0, big ? 3 : 0).map((g) =>
    `<li class="${g.name === r.word ? "target" : ""}"><span>${esc(ko(g.name))}</span><span class="num">${pct(g.p)}</span></li>`).join("");
  const guesses = rows ? `<p class="small think">AI의 생각</p><ul>${rows}</ul>` : "";
  return `<figure class="tile ${r.ok ? "ok" : "no"}"><img src="${r.img}" alt="${esc(word)} 그림"><figcaption><div class="w">${esc(word)}<small>${status}</small></div>${guesses}</figcaption></figure>`;
}

function end() {
  S.state = "end";
  camStop();
  const hits = S.results.filter((r) => r.ok).length;
  S.score = average();
  $("finalScore").textContent = S.score;
  $("finalText").textContent = `${ROUNDS}개 중 ${hits}개를 AI가 맞혔어요.`;
  const missed = S.results.filter((r) => !r.ok && r.top && r.top.length);   // a blank pad confused nobody
  $("confusedWrap").hidden = !missed.length;
  $("confused").innerHTML = missed.map((r) => tile(r, true)).join("");
  $("all").innerHTML = S.results.map((r) => tile(r)).join("");
  hud(); $("round").textContent = "끝"; show("results");
  speak(`${S.score}점! ${ROUNDS}개 중 ${hits}개를 맞혔어요`);
}

/* ---------------------------------------------------------------- the camera */

const camOn = () => !!S.cam?.on;

function camLook() {
  if (!camOn() || S.state !== "draw") return;
  const ink = S.cam.read(pad);
  const was = S.ink; S.ink = ink;
  S.drawn = ink > 0; $("padHint").hidden = S.drawn;
  // the drawing changed (more lines, another sheet): as a pen stroke would
  if (Math.abs(ink - was) > 0.04 * Math.max(ink, was, 1)) S.touched = performance.now();
  if (S.drawn) think();
  else if (was) { S.top = null; drawTop([]); bubble(); }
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
  if (S.state === "draw") { clearPad(); SECONDS = CAM_SECONDS; }
  toast(TIMED ? `종이에 그리고 카메라 네모 안에 비춰 주세요. 카메라로 할 때는 한 판에 ${CAM_SECONDS}초예요.`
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

/* ---------------------------------------------------------------- wiring */

$("camBtn").addEventListener("click", () => { if (camOn()) { camStop(); clearPad(); } else camStart(); });
document.addEventListener("visibilitychange", () => { if (document.hidden && camOn()) camStop(); });

function setRounds(n) {
  ROUNDS = CHOICES.includes(n) ? n : 10;
  for (const b of document.querySelectorAll("#rounds button")) b.setAttribute("aria-pressed", String(Number(b.dataset.n) === ROUNDS));
  $("introRounds").textContent = `${ROUNDS}판`;
  try { localStorage.setItem("easydraw.rounds", String(ROUNDS)); } catch {}
}

function setTimed(on) {
  TIMED = on;
  for (const b of document.querySelectorAll("#limit button")) b.setAttribute("aria-pressed", String((b.dataset.on === "1") === TIMED));
  $("introTime").innerHTML = TIMED ? "<b>20초</b> 안에" : "<b>시간 제한 없이</b>";
  $("game").classList.toggle("untimed", !TIMED);
  try { localStorage.setItem("easydraw.timed", TIMED ? "1" : "0"); } catch {}
}

$("start").addEventListener("click", () => { if (S.model) newGame(); });
$("limit").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setTimed(b.dataset.on === "1"); });
$("rounds").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setRounds(Number(b.dataset.n)); });
$("count").addEventListener("click", begin);
$("clear").addEventListener("click", () => { if (S.state === "draw") clearPad(); });
$("skip").addEventListener("click", () => { if (S.won) complete(); else lose("skip"); });
$("nextBtn").addEventListener("click", next);
$("again").addEventListener("click", newGame);
$("sound").addEventListener("click", () => { setSound(!S.sound); if (S.sound) speak("소리를 켰어요"); });
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    if (S.state === "ready") { e.preventDefault(); begin(); }
    else if (S.state === "done") { e.preventDefault(); next(); }
    else if (S.state === "draw" && S.won && e.key === "Enter") { e.preventDefault(); complete(); }
  }
});

try { setSound(localStorage.getItem("easydraw.sound") === "1"); } catch { setSound(false); }
try { setRounds(Number(localStorage.getItem("easydraw.rounds")) || 10); } catch { setRounds(10); }
try { setTimed(localStorage.getItem("easydraw.timed") !== "0"); } catch { setTimed(true); }
if (!("speechSynthesis" in window)) $("sound").hidden = true;
ink.fillStyle = "#fff"; ink.fillRect(0, 0, PAD, PAD);
show("intro");

(async () => {
  try {
    S.model = await Classifier.load((done, total) => {
      const mb = (n) => (n / 1048576).toFixed(1);
      if (total) {
        $("loadBar").style.width = `${Math.round((done / total) * 100)}%`;
        $("loadText").textContent = `AI 모델 내려받는 중… ${mb(done)} / ${mb(total)} MB`;
      } else {
        $("loadText").textContent = `AI 모델 내려받는 중… ${mb(done)} MB`;
      }
    });
    // a first run so the first guess in the game is quick
    const blank = Object.assign(document.createElement("canvas"), { width: 64, height: 64 });
    const g = blank.getContext("2d"); g.fillStyle = "#fff"; g.fillRect(0, 0, 64, 64); g.fillStyle = "#000"; g.fillRect(20, 20, 24, 24);
    await S.model.guess(blank, 1);
    $("loadBar").style.width = "100%";
    $("loadText").textContent = `준비 완료! AI가 ${S.model.names.length}가지 그림을 알아요.`;
    $("start").disabled = false; $("start").textContent = "게임 시작";
    $("start").focus();
  } catch (e) {
    console.error(e);
    $("start").textContent = "다시 불러오기"; $("start").disabled = false;
    $("start").onclick = () => location.reload();
    $("loadText").textContent = `AI 모델을 불러오지 못했어요: ${e.message || e}`;
  }
})();
