// Viewer UI: lists examples, steps through an utterance word by word, renders the scene with three.js.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Player, Scene } from "./interpreter.js";
import { replayLiveEdit } from "./live_scene.mjs";
import { loadEnvironment } from "./environment.mjs";

const DATASETS = {
  "Audio model · test (predicted)": "../data/examples/audio_build_test_pred.jsonl",
  "Test set · gold": "../data/train/20261017-174314-norm/test_examples.jsonl",
  "Opus v0.3.1 (training data) · valid": "../data/examples/runs/20261017-174314/valid.jsonl",
  "Opus v0.3.1 (training data) · rejected": "../data/examples/runs/20261017-174314/rejected.jsonl",
  "Opus pilot v0.3 · valid": "../data/examples/runs/20261016-174817/valid.jsonl",
  "Opus pilot v0.3 · rejected": "../data/examples/runs/20261016-174817/rejected.jsonl",
  "Transposition test (20)": "../data-gen/transpose/minecraft_01.json",
};
const DEFAULT_COLORS = {
  box: "#c9c3b8", cylinder: "#b8b2a7", sphere: "#9ac17c", plane: "#8fbf6a", extrude: "#8b3a2b",
  house: "#f2e6d0", tree: "#4a9a3a", window: "#88bbdd", door: "#5a3a22", table: "#8b5a2b", chair: "#a0522d",
};

const $ = (id) => document.getElementById(id);
let examples = [];
let current = null; // { ex, player, index }
let playTimer = null;
let visualEnvironment = null;

// ---------- three.js setup ----------
const canvas = $("canvas");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.shadowMap.enabled = true;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xe8eef3);
const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 1000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8d7c5a, 0.8));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(20, 40, 25);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -40, right: 40, top: 40, bottom: -40 });
scene.add(sun);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshStandardMaterial({ color: 0xd9dfd2 }));
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.01;
ground.receiveShadow = true;
scene.add(ground);
scene.add(new THREE.GridHelper(200, 200, 0xb8c0b0, 0xc9d0c2));
const world = new THREE.Group();
scene.add(world);

function resize() {
  const { clientWidth: w, clientHeight: h } = canvas.parentElement;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
let renderedFrame = 0;
let lastRenderedObjects = 0;
const pendingRenderEvidence = [];
renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
  renderedFrame += 1;
  lastRenderedObjects = world.children.length;
  updateTelemetry();
  for (const evidence of pendingRenderEvidence.splice(0)) {
    if (live !== evidence.session) continue;
    const { session, ...details } = evidence;
    api("/api/rendered", { ...details, session_id: session.id, shown_at_ms: Date.now(),
      rendered_frame: renderedFrame, visible_objects: world.children.length,
      draw_calls: renderer.info.render.calls,
      objects: session.scene.drawables().map(({ id, brick, p, center, state }) => ({ id, brick, p, center, state }))
    }).catch(() => {});
  }
});

// ---------- meshes ----------
function material(item, override) {
  const p = item.p;
  const m = new THREE.MeshStandardMaterial({ color: new THREE.Color(override ?? p.color ?? DEFAULT_COLORS[item.brick] ?? "#cccccc") });
  if (p.finish === "glass") Object.assign(m, { transparent: true, opacity: 0.5, roughness: 0.1, metalness: 0.2 });
  if (p.finish === "metal") Object.assign(m, { metalness: 0.8, roughness: 0.3 });
  if (p.finish === "wood") m.roughness = 0.9;
  if (p.finish === "stone") Object.assign(m, { roughness: 1, flatShading: true });
  if (item.state === "ghost") {
    Object.assign(m, { transparent: true, opacity: Math.min(m.opacity, 0.4), depthWrite: false });
    m.emissive = new THREE.Color(item.flash ? 0xff8800 : 0x2266ff);
    m.emissiveIntensity = 0.35;
  }
  return m;
}

function prism(w, h, d, shed) {
  const s = new THREE.Shape();
  s.moveTo(-w / 2, 0);
  s.lineTo(w / 2, 0);
  s.lineTo(shed ? w / 2 : 0, h);
  if (shed) s.lineTo(-w / 2, 0);
  s.closePath();
  const g = new THREE.ExtrudeGeometry(s, { depth: d, bevelEnabled: false });
  g.translate(0, 0, -d / 2);
  return g;
}

function mesh(geometry, mat, y = 0) {
  const m = new THREE.Mesh(geometry, mat);
  m.position.y = y;
  m.castShadow = m.receiveShadow = true;
  return m;
}

function meshAt(geometry, mat, x, y, z) {
  const m = mesh(geometry, mat);
  m.position.set(x, y, z);
  return m;
}

/** Build the three.js object for one drawable; origin = its bounding-box centre. */
function build(item) {
  const p = item.p, g = new THREE.Group(), s = p.scale ?? 1;
  const mat = (c) => material(item, c);
  switch (item.brick) {
    case "box": g.add(mesh(new THREE.BoxGeometry(p.w, p.h, p.d), mat())); break;
    case "cylinder": g.add(mesh(new THREE.CylinderGeometry(p.r_top ?? p.r, p.r, p.h, 32), mat())); break;
    case "sphere": g.add(mesh(new THREE.SphereGeometry(p.r, 32, 16), mat())); break;
    case "plane": g.add(mesh(new THREE.BoxGeometry(p.w, 0.05, p.d), mat())); break;
    case "extrude": {
      const h = p.w * 0.4;
      g.add(mesh(p.profile === "arch" ? new THREE.BoxGeometry(p.w, h, p.d) : prism(p.w, h, p.d, p.profile === "shed"), mat(), -h / 2));
      break;
    }
    case "house": {
      const body = p.floors * 3, roof = p.roof === "flat" ? 0.3 : p.w * 0.4, H = body + roof;
      g.add(mesh(new THREE.BoxGeometry(p.w, body, p.d), mat(), -H / 2 + body / 2));
      const roofMat = material(item, "#8b3a2b");
      g.add(p.roof === "flat"
        ? mesh(new THREE.BoxGeometry(p.w + 0.3, roof, p.d + 0.3), roofMat, H / 2 - roof / 2)
        : mesh(prism(p.w + 0.6, roof, p.d + 0.6), roofMat, -H / 2 + body));
      break;
    }
    case "tree": {
      const skin = visualEnvironment?.buildTree(item, (color) => material(item, color));
      if (skin) { g.add(skin); break; }
      const h = p.h, trunk = h * 0.4;
      g.add(mesh(new THREE.CylinderGeometry(h * 0.04, h * 0.06, trunk, 12), material(item, "#6b4423"), -h / 2 + trunk / 2));
      g.add(p.kind === "pine"
        ? mesh(new THREE.ConeGeometry(h * 0.25, h * 0.7, 12), mat(), h / 2 - h * 0.35)
        : mesh(new THREE.IcosahedronGeometry(h * 0.25, 1), mat(), h / 2 - h * 0.25));
      break;
    }
    case "window": g.add(mesh(new THREE.BoxGeometry(p.w, p.h, 0.1), mat())); break;
    case "door": g.add(mesh(new THREE.BoxGeometry(p.w, p.h, 0.12), mat())); break;
    case "table": {
      g.add(mesh(new THREE.BoxGeometry(p.w, 0.06, p.d), mat(), 0.75 / 2 - 0.03));
      for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]])
        g.add(meshAt(new THREE.BoxGeometry(0.06, 0.72, 0.06), mat(), x * (p.w / 2 - 0.08), -0.03, z * (p.d / 2 - 0.08)));
      break;
    }
    case "chair": {
      g.add(mesh(new THREE.BoxGeometry(0.5, 0.06, 0.5), mat(), 0));
      g.add(meshAt(new THREE.BoxGeometry(0.5, 0.45, 0.06), mat(), 0, 0.22, -0.22));
      for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]])
        g.add(meshAt(new THREE.BoxGeometry(0.05, 0.45, 0.05), mat(), x * 0.2, -0.23, z * 0.2));
      break;
    }
    default: g.add(mesh(new THREE.BoxGeometry(1, 1, 1), mat()));
  }
  if (s !== 1) g.scale.setScalar(s);
  g.position.set(...item.center);
  g.rotation.y = THREE.MathUtils.degToRad(item.rotate || 0);
  return g;
}

function draw(sceneModel = current.player.scene) {
  world.clear();
  for (const item of sceneModel.drawables()) {
    try { world.add(build(item)); } catch (e) { console.warn("cannot draw", item, e); }
  }
}

function frame() {
  // fit the camera on the final scene of the example
  const p = new Player(current.ex);
  p.playAll();
  fitScene(p.scene);
}

function fitScene(sceneModel) {
  const sb = sceneModel.sceneBox(); // full extents, not just centres
  const box = sb
    ? new THREE.Box3(new THREE.Vector3(...sb.min), new THREE.Vector3(...sb.max))
    : new THREE.Box3(new THREE.Vector3(-2, 0, -2), new THREE.Vector3(2, 2, 2));
  const size = Math.max(4, box.getSize(new THREE.Vector3()).length());
  const c = box.getCenter(new THREE.Vector3());
  const dockFraction = Math.min(0.5, $("bar").offsetHeight / Math.max(1, canvas.parentElement.clientHeight));
  const portrait = camera.aspect < 0.9;
  const framingMargin = portrait ? Math.max(1.4, 0.85 / (1 - dockFraction)) : 1;
  controls.target.copy(c);
  // Looking slightly below the model raises it into the area above the floating dock.
  if (portrait) controls.target.y -= size * dockFraction * 0.4;
  camera.position.set(c.x + size * 0.9 * framingMargin,
    c.y + size * 0.7 * framingMargin, c.z + size * 1.1 * framingMargin);
}

// ---------- UI ----------
function esc(s) { return String(s).replace(/[&<>]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[ch]); }

function renderUtterance() {
  const { player } = current;
  $("utterance").innerHTML = player.tokens.map((t, i) => {
    const done = i < player.i ? " done" : "";
    if (t.type === "marker") return `<span class="marker${done}">${t.key === "commit" ? "commit" : t.key}</span>`;
    return `<span class="word${done}">${esc(t.text)}</span>`;
  }).join(" ");
}

function renderEdits() {
  const { ex, player } = current;
  const keys = Object.keys(ex.edits ?? {});
  $("edits").innerHTML = keys.map((k) => {
    const on = player.applied.includes(k);
    return `<li class="${on ? "on" : ""}"><b>${k}</b> <code>${esc(ex.edits[k])}</code></li>`;
  }).join("") + (ex.commit?.length ? `<li class="${player.applied.includes("commit") ? "on" : ""}"><b>commit</b> <code>${esc(ex.commit.join(", "))}</code></li>` : "");
  const log = player.scene.log;
  $("log").innerHTML = log.length ? log.map((l) => `<li>${esc(l)}</li>`).join("") : "<li class=muted>none</li>";
}

function refresh() { renderUtterance(); renderEdits(); draw(); }

function select(index) {
  stop();
  const ex = examples[index];
  current = { ex, index, player: new Player(ex) };
  document.querySelectorAll("#list li").forEach((li, i) => li.classList.toggle("sel", i === index));
  $("seed").textContent = ex.seed_text || "—";
  const kn = ex.meta?.knobs;
  $("knobs").textContent = kn ? `${kn.scene_type} · ${kn.persona} · ${kn.disfluency}` : "";
  $("scene").innerHTML = (ex.scene_before ?? []).map((l) => `<code>${esc(typeof l === "string" ? l : JSON.stringify(l))}</code>`).join("<br>") || "<span class=muted>empty</span>";
  $("errors").innerHTML = (ex.errors ?? []).map((e) => `<li>${esc(e)}</li>`).join("");
  $("errorsBox").hidden = !(ex.errors ?? []).length;
  frame();
  refresh();
}

function step() {
  if (!current || current.player.done) return stop();
  current.player.step();
  refresh();
}

function play() {
  if (playTimer) return stop();
  $("play").textContent = "⏸ pause";
  playTimer = setInterval(() => (current.player.done ? stop() : step()), 450);
}

function stop() {
  clearInterval(playTimer);
  playTimer = null;
  $("play").textContent = "▶ play";
}

function reset() { stop(); current.player.reset(); refresh(); }
function end() { stop(); current.player.playAll(); refresh(); }

async function loadDataset(name) {
  const res = await fetch(DATASETS[name]);
  if (!res.ok) { $("list").innerHTML = `<li class=muted>cannot load ${esc(DATASETS[name])}</li>`; return; }
  const text = await res.text();
  examples = DATASETS[name].endsWith(".jsonl") ? text.trim().split("\n").filter(Boolean).map(JSON.parse) : JSON.parse(text).examples;
  $("count").textContent = `${examples.length} examples`;
  $("list").innerHTML = examples.map((ex, i) =>
    `<li data-i="${i}"><span class="num">${i + 1}</span>${esc(ex.utterance.replace(/‹[^›]*›/g, "").replace(/\s+/g, " ").trim())}</li>`).join("");
  $("list").querySelectorAll("li[data-i]").forEach((li) => {
    li.tabIndex = 0;
    li.setAttribute("role", "button");
    li.addEventListener("click", () => select(+li.dataset.i));
    li.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); event.stopPropagation(); select(+li.dataset.i); }
    });
  });
  if (examples.length) select(0);
}

$("dataset").innerHTML = Object.keys(DATASETS).map((n) => `<option>${esc(n)}</option>`).join("");
$("dataset").addEventListener("change", (e) => loadDataset(e.target.value));
$("next").addEventListener("click", step);
$("play").addEventListener("click", play);
$("reset").addEventListener("click", reset);
$("end").addEventListener("click", end);
$("fit").addEventListener("click", () => live ? fitScene(live.scene) : current && frame());
$("prev").addEventListener("click", () => current && select(Math.max(0, current.index - 1)));
$("after").addEventListener("click", () => current && select(Math.min(examples.length - 1, current.index + 1)));
addEventListener("keydown", (e) => {
  if (!current || e.target.closest("select,input,button,a,textarea,[contenteditable]") || live) return;
  if (e.key === "ArrowRight") step();
  else if (e.key === " ") { e.preventDefault(); play(); }
  else if (e.key === "ArrowDown") select(Math.min(examples.length - 1, current.index + 1));
  else if (e.key === "ArrowUp") select(Math.max(0, current.index - 1));
  else if (e.key === "r") reset();
});

// ---------- live mode: words go to the trained model (data-gen/live_server.py) ----------
let live = null; // { scene, tokens: [{type, text|key}], sent: number, queue: Promise }
let telemetrySignature = "";

// Only observed model results and completed renderer calls populate this HUD.
function updateTelemetry() {
  const modelScene = live?.scene ?? current?.player.scene;
  const lastSeconds = live?.times.at(-1);
  const lastMilliseconds = Number.isFinite(lastSeconds) ? Math.round(lastSeconds * 1000) : null;
  const datasetName = $("dataset").value;
  const source = live ? live.source === "wav" ? "Recorded audio · WAV"
    : live.source === "microphone" ? "Microphone audio"
    : live.audio ? "Acoustic model session" : live.id ? "Text model session" : "Connecting…"
    : datasetName.includes("gold") ? "Reference scene replay"
    : datasetName.includes("predicted") ? "Saved model prediction" : "Saved example replay";
  const input = !live ? "Not streaming" : live.connectionFailed ? "Connection unavailable"
    : live.pollFailed ? "Waiting for server response"
    : !live.id ? "Connecting to model"
    : live.source === "wav" ? "WAV events received"
    : live.source === "microphone" ? "Microphone events received"
    : live.audio ? live.times.length ? "Audio events received" : "Awaiting an audio stream"
    : $("mic").classList.contains("on") ? "Browser speech → text" : "Typed words";
  const warningCount = modelScene?.log.length ?? 0;
  const rejectedCount = live?.rejections.length ?? 0;
  const editCount = live ? live.lines.length : current?.player.applied.length ?? 0;
  const badge = live ? live.connectionFailed ? "OFFLINE" : live.id ? "CONNECTED" : "CONNECTING" : "REPLAY";
  const signature = JSON.stringify([source, input, lastMilliseconds, lastRenderedObjects,
    editCount, warningCount, rejectedCount, badge]);
  if (signature === telemetrySignature) return;
  telemetrySignature = signature;
  $("telemetrySource").textContent = source;
  $("telemetryInput").textContent = input;
  $("telemetryInference").innerHTML = `${lastMilliseconds ?? "—"}<small> ms</small>`;
  $("telemetryObjects").textContent = lastRenderedObjects;
  $("telemetryEditLabel").textContent = live ? "Accepted edits" : "Applied markers";
  $("telemetryEdits").textContent = editCount;
  $("telemetryWarnings").textContent = warningCount;
  $("telemetryRejected").textContent = rejectedCount;
  $("telemetryWarnings").classList.toggle("has-warning", warningCount > 0);
  $("telemetryRejected").classList.toggle("has-warning", rejectedCount > 0);
  $("sessionBadge").textContent = badge;
  $("sessionBadge").classList.toggle("live", !!live?.id && !live.connectionFailed);
}

for (const [buttonId, panelId] of [["libraryToggle", "libraryPanel"], ["inspectorToggle", "info"]]) {
  $(buttonId).addEventListener("click", () => {
    const opening = $(panelId).hidden;
    for (const [otherButton, otherPanel] of [["libraryToggle", "libraryPanel"], ["inspectorToggle", "info"]]) {
      $(otherPanel).hidden = true;
      $(otherButton).setAttribute("aria-expanded", "false");
    }
    $(panelId).hidden = !opening;
    $(buttonId).setAttribute("aria-expanded", String(opening));
  });
}
addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  for (const [button, panel] of [["libraryToggle", "libraryPanel"], ["inspectorToggle", "info"]]) {
    if (!$(panel).hidden) { $(panel).hidden = true; $(button).setAttribute("aria-expanded", "false"); $(button).focus(); }
  }
});

async function api(path, body) {
  const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

function renderLive() {
  $("utterance").innerHTML = live.tokens.map((t) => t.type === "marker"
    ? `<span class="marker done">${esc(t.key)}</span>` : `<span class="word done">${esc(t.text)}</span>`).join(" ") || "<span class=muted>say or type something…</span>";
  $("edits").innerHTML = live.lines.map((l) => `<li class="on"><code>${esc(l)}</code></li>`).join("") || "<li class=muted>none yet</li>";
  const log = [...live.scene.log, ...live.rejections.map(({ line, error }) => `Rejected model edit: ${line} (${error})`)];
  $("log").innerHTML = log.length ? log.map((l) => `<li>${esc(l)}</li>`).join("") : "<li class=muted>none</li>";
  draw(live.scene);
}

function applyLiveLine(session, line) {
  try {
    const next = replayLiveEdit(session.before, session.lines, line);
    session.scene = next.scene;
    session.lines = next.lines;
    session.tokens.push({ type: "marker", key: line.startsWith("commit ") ? "commit" : String(session.lines.length) });
  } catch (error) {
    session.rejections.push({ line, error: String(error.message) });
    session.tokens.push({ type: "marker", key: "rejected" });
  }
}

async function startLive() {
  if (live?.poll) clearInterval(live.poll);
  stopMic();
  stop();
  const fromExample = $("liveStart").value === "example" && current;
  const sceneLines = fromExample ? current.ex.scene_before.filter((l) => typeof l === "string") : [];
  const scene = new Scene();
  for (const l of sceneLines) scene.apply(l, "solid");
  scene.frozen = true;
  live = { scene, before: sceneLines, tokens: [], lines: [], rejections: [], sent: 0, queue: Promise.resolve(), times: [] };
  const session = live;
  $("liveToggle").classList.add("on");
  $("live").hidden = false;
  $("liveInput").hidden = true;
  $("mic").hidden = true;
  $("liveInput").value = "";
  $("liveInput").focus();
  $("seed").textContent = "live";
  $("scene").innerHTML = sceneLines.map((l) => `<code>${esc(l)}</code>`).join("<br>") || "<span class=muted>empty</span>";
  try {
    const r = await api("/api/reset", { scene_before: sceneLines });
    if (live !== session) return;
    session.audio = !!r.audio;
    session.id = r.session_id;
    $("liveInput").hidden = session.audio;
    $("mic").hidden = session.audio;
    for (const id of ["dataset", "reset", "next", "play", "end", "prev", "after"]) $(id).disabled = true;
    $("list").style.pointerEvents = "none";
    $("mode").textContent = session.audio ? "Streaming audio model" : "Text model";
    $("mode").classList.toggle("audio", session.audio);
    $("liveToggle").textContent = "■ disconnect";
    $("liveStatus").textContent = r.audio ? "Audio model connected · waiting for a WAV or microphone stream" : "Text model connected · enter your request";
    if (r.audio) pollAudio(session);
    fitScene(scene);
  } catch (e) {
    if (live !== session) return;
    session.connectionFailed = true;
    $("mode").textContent = "Disconnected";
    $("liveStatus").textContent = "Cannot connect to the local model server. Check its terminal and reconnect.";
  }
  renderLive();
}

/** Audio server: the mic client sends the words; the viewer polls the edits and applies them. */
function pollAudio(session) {
  let since = 0;
  session.poll = setInterval(async () => {
    if (live !== session) return clearInterval(session.poll);
    if (session.polling) return; // the server can take longer than 300 ms: never two requests at once
    session.polling = true;
    const res = await fetch(`/api/events?since=${since}`).then((x) => x.json()).catch(() => null);
    session.polling = false;
    session.pollFailed = !res;
    if (!res || !res.events.length || live !== session) return;
    for (const ev of res.events) {
      if (!ev.is_audio_tail) session.tokens.push({ type: "word", text: ev.word });
      session.times.push(ev.seconds);
      if (ev.source) session.source = ev.source;
      for (const line of ev.edits) {
        applyLiveLine(session, line);
      }
    }
    since += res.events.length;
    const avgMs = 1000 * session.times.reduce((a, b) => a + b, 0) / session.times.length;
    const source = session.source === "wav" ? "recorded audio stream" : session.source === "microphone" ? "microphone stream" : "audio stream";
    const wordCount = session.tokens.filter((token) => token.type === "word").length;
    $("liveStatus").textContent = `${source} · ${wordCount} words · ${since} model steps · ${session.lines.length} edits · ${avgMs.toFixed(0)} ms/model step`;
    if (!session.framed && session.scene.sceneBox()) { fitScene(session.scene); session.framed = true; }
    renderLive();
    pendingRenderEvidence.push({ session, word_count: wordCount, edit_count: session.lines.length,
      rejected_edits: [...session.rejections],
      warnings: [...session.scene.log, ...session.rejections.map(({ line }) => `Rejected model edit: ${line}`)] });
  }, 300);
}

function stopLive() {
  if (live?.poll) clearInterval(live.poll);
  live = null;
  stopMic();
  $("liveToggle").classList.remove("on");
  $("liveToggle").textContent = "● connect model";
  $("mode").textContent = "Saved examples";
  $("mode").classList.remove("audio");
  $("liveInput").hidden = false;
  $("mic").hidden = false;
  for (const id of ["dataset", "reset", "next", "play", "end", "prev", "after"]) $(id).disabled = false;
  $("list").style.pointerEvents = "";
  $("live").hidden = true;
  if (current) select(current.index);
}

/** Send one word to the model, apply what it returns. Words are queued so their order is kept. */
function feed(word) {
  if (!live || live.audio || !word) return;
  const session = live;
  session.queue = session.queue.then(async () => {
    if (live !== session) return;
    session.tokens.push({ type: "word", text: word });
    try {
      const { edits, seconds } = await api("/api/feed", { word });
      session.times.push(seconds);
      for (const line of edits) {
        applyLiveLine(session, line);
      }
      const avg = session.times.reduce((a, b) => a + b, 0) / session.times.length;
      $("liveStatus").textContent = `${seconds.toFixed(2)} s for "${word}" · avg ${avg.toFixed(2)} s/word`;
    } catch (e) {
      $("liveStatus").textContent = String(e.message);
    }
    if (live === session) renderLive();
  });
}

// typed input: every completed word (followed by a space) is sent
$("liveInput").addEventListener("input", (e) => {
  if (!live) return;
  const words = e.target.value.split(/\s+/);
  const complete = /\s$/.test(e.target.value) ? words.filter(Boolean) : words.slice(0, -1).filter(Boolean);
  while (live.sent < complete.length) feed(complete[live.sent++]);
});
$("liveInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && live) {
    const words = e.target.value.split(/\s+/).filter(Boolean);
    while (live.sent < words.length) feed(words[live.sent++]);
  }
});
$("liveToggle").addEventListener("click", () => (live ? stopLive() : startLive()));
$("liveStart").addEventListener("change", () => live && startLive());

// microphone: Chrome's speech recognition; a word is sent once the next one has been heard (it is stable)
let rec = null;
function stopMic() { if (rec) { rec.onend = null; rec.stop(); rec = null; } $("mic").classList.remove("on"); }
$("mic").addEventListener("click", () => {
  if (rec) return stopMic();
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { $("liveStatus").textContent = "no speech recognition in this browser (use Chrome)"; return; }
  rec = new SR();
  Object.assign(rec, { continuous: true, interimResults: true, lang: "en-US" });
  let heard = 0; // words already sent, counted over the whole session
  let base = 0;  // words in finished results
  rec.onresult = (ev) => {
    const finals = [], interim = [];
    for (let i = 0; i < ev.results.length; i++) {
      const words = ev.results[i][0].transcript.trim().split(/\s+/).filter(Boolean);
      (ev.results[i].isFinal ? finals : interim).push(...words);
    }
    const all = [...finals, ...interim];
    const stable = interim.length ? all.slice(0, -1) : all; // the last interim word may still change
    while (heard < stable.length) feed(stable[heard++].toLowerCase().replace(/[.?!]$/, ""));
    $("liveInput").value = all.join(" ");
    base = finals.length;
  };
  rec.onend = () => { if (rec) { heard = 0; rec.start(); } }; // keep listening; a new session restarts the count
  rec.start();
  $("mic").classList.add("on");
});

resize();
if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(() => {
    document.documentElement.style.setProperty("--dock-height", `${$("bar").offsetHeight}px`);
  }).observe($("bar"));
}
$("liveToggle").disabled = true;
visualEnvironment = await loadEnvironment({ renderer, scene, ground, sun });
$("liveToggle").disabled = false;
loadDataset(Object.keys(DATASETS)[0]);
