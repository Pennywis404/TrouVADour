// Viewer UI: lists examples, steps through an utterance word by word, renders the scene with three.js.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Player } from "./interpreter.js";

const DATASETS = {
  "Opus pilot · valid": "../data/examples/valid.jsonl",
  "Opus pilot · rejected": "../data/examples/rejected.jsonl",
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
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });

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

function draw() {
  world.clear();
  for (const item of current.player.scene.drawables()) {
    try { world.add(build(item)); } catch (e) { console.warn("cannot draw", item, e); }
  }
}

function frame() {
  // fit the camera on the final scene of the example
  const p = new Player(current.ex);
  p.playAll();
  const sb = p.scene.sceneBox(); // full extents, not just centres
  const box = sb
    ? new THREE.Box3(new THREE.Vector3(...sb.min), new THREE.Vector3(...sb.max))
    : new THREE.Box3(new THREE.Vector3(-2, 0, -2), new THREE.Vector3(2, 2, 2));
  const size = Math.max(4, box.getSize(new THREE.Vector3()).length());
  const c = box.getCenter(new THREE.Vector3());
  controls.target.copy(c);
  camera.position.set(c.x + size * 0.9, c.y + size * 0.7, c.z + size * 1.1);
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
  $("list").querySelectorAll("li[data-i]").forEach((li) => li.addEventListener("click", () => select(+li.dataset.i)));
  if (examples.length) select(0);
}

$("dataset").innerHTML = Object.keys(DATASETS).map((n) => `<option>${esc(n)}</option>`).join("");
$("dataset").addEventListener("change", (e) => loadDataset(e.target.value));
$("next").addEventListener("click", step);
$("play").addEventListener("click", play);
$("reset").addEventListener("click", reset);
$("end").addEventListener("click", end);
$("prev").addEventListener("click", () => current && select(Math.max(0, current.index - 1)));
$("after").addEventListener("click", () => current && select(Math.min(examples.length - 1, current.index + 1)));
addEventListener("keydown", (e) => {
  if (!current || e.target.tagName === "SELECT") return;
  if (e.key === "ArrowRight") step();
  else if (e.key === " ") { e.preventDefault(); play(); }
  else if (e.key === "ArrowDown") select(Math.min(examples.length - 1, current.index + 1));
  else if (e.key === "ArrowUp") select(Math.max(0, current.index - 1));
  else if (e.key === "r") reset();
});

resize();
loadDataset(Object.keys(DATASETS)[0]);
