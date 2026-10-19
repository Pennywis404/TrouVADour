// Score the FINAL scene of predictions against the gold final scene.
//
// Both edit lists are replayed with the viewer's interpreter (same code for gold and
// prediction), then the drawn objects are matched name-free: same brick, same color,
// bounding-box IoU >= 0.5. Objects left untouched from scene_before on both sides are
// not counted (they would give free points). Timing is ignored here.
//
// Usage (from data-gen/):
//   node score_scene.mjs ../data/train/<run>/test_examples.jsonl ../data/train/<run>/eval_<name>.jsonl [...]
//   eval file "gold"  -> gold vs gold (sanity check, must give 1.0)
//   eval file "empty" -> a model that never edits (floor)
import { readFileSync } from "node:fs";
import { Scene, baseSize } from "../viewer/interpreter.js";

const IOU_MIN = 0.5;
let dropped = [];

function build(sceneBefore, lines) {
  const scene = new Scene();
  for (const l of sceneBefore) if (typeof l === "string") scene.apply(l, "solid");
  scene.frozen = true;
  for (const line of lines) {
    if (line.startsWith("commit ")) scene.commit(line.slice(7).split(",").map((x) => x.trim()));
    else scene.apply(line);
  }
  return scene;
}

/** Replay, dropping any line that crashes the interpreter (e.g. "+ x: repeat of=x" loops forever). */
function replay(sceneBefore, lines) {
  let kept = [], scene = build(sceneBefore, []);
  for (const line of lines) {
    try {
      const next = build(sceneBefore, [...kept, line]);
      next.drawables();
      kept.push(line);
      scene = next;
    } catch {
      dropped.push(line);
    }
  }
  return scene.drawables().map((d) => {
    const half = baseSize(d.brick, d.p).map((v) => v / 2);
    return { brick: d.brick, color: d.p.color ?? null,
      min: d.center.map((c, i) => c - half[i]), max: d.center.map((c, i) => c + half[i]) };
  });
}

function iou(a, b) {
  let inter = 1, va = 1, vb = 1;
  for (let i = 0; i < 3; i++) {
    // flat things (planes, windows) get a minimum thickness so their volume is not ~0
    const [a0, a1] = a.max[i] - a.min[i] < 0.1 ? [a.min[i] - 0.05, a.max[i] + 0.05] : [a.min[i], a.max[i]];
    const [b0, b1] = b.max[i] - b.min[i] < 0.1 ? [b.min[i] - 0.05, b.max[i] + 0.05] : [b.min[i], b.max[i]];
    inter *= Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));
    va *= a1 - a0;
    vb *= b1 - b0;
  }
  return inter / (va + vb - inter);
}

const same = (a, b) => a.brick === b.brick && a.color === b.color && iou(a, b) >= IOU_MIN;
const untouched = (o, before) => before.some((b) => same(o, b) && iou(o, b) > 0.999);

/** Greedy one-to-one matching by IoU; returns {tp, fp, fn} over the objects that count. */
function compare(gold, pred, before) {
  const pairs = [];
  gold.forEach((g, i) => pred.forEach((p, j) => { if (same(g, p)) pairs.push([iou(g, p), i, j]); }));
  pairs.sort((x, y) => y[0] - x[0]);
  const gUsed = new Set(), pUsed = new Set();
  let tp = 0;
  for (const [, i, j] of pairs) {
    if (gUsed.has(i) || pUsed.has(j)) continue;
    gUsed.add(i); pUsed.add(j);
    if (!(untouched(gold[i], before) && untouched(pred[j], before))) tp++;
  }
  const fn = gold.filter((g, i) => !gUsed.has(i)).length;
  const fp = pred.filter((p, j) => !pUsed.has(j)).length;
  return { tp, fp, fn };
}

const f1 = ({ tp, fp, fn }) => (tp + fp + fn ? (2 * tp) / (2 * tp + fp + fn) : 1);
const sum = (rows) => rows.reduce((s, r) => ({ tp: s.tp + r.tp, fp: s.fp + r.fp, fn: s.fn + r.fn }), { tp: 0, fp: 0, fn: 0 });

/** 95% bootstrap interval of micro-F1 over examples (fixed seed, reproducible). */
function bootstrap(rows, n = 2000) {
  let s = 42;
  const rand = () => ((s = (s * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
  const vals = [];
  for (let k = 0; k < n; k++) vals.push(f1(sum(rows.map(() => rows[Math.floor(rand() * rows.length)]))));
  vals.sort((a, b) => a - b);
  return [vals[Math.floor(0.025 * n)], vals[Math.floor(0.975 * n)]];
}

const [testPath, ...evalPaths] = process.argv.slice(2);
const examples = readFileSync(testPath, "utf8").trim().split("\n").map(JSON.parse);
const goldLines = (ex) => {
  // gold stream order = marker order in the utterance
  const out = [];
  for (const m of ex.utterance.matchAll(/‹(\d+|commit)›/g)) {
    if (m[1] === "commit") { if (ex.commit?.length) out.push(`commit ${ex.commit.join(", ")}`); }
    else out.push(ex.edits[m[1]]);
  }
  return out;
};

for (const path of evalPaths) {
  dropped = [];
  let preds;
  if (path === "gold") preds = examples.map(goldLines);
  else if (path === "empty") preds = examples.map(() => []);
  else {
    const rows = readFileSync(path, "utf8").trim().split("\n").map(JSON.parse);
    if (rows.length !== examples.length) throw new Error(`${path}: ${rows.length} rows, expected ${examples.length}`);
    rows.forEach((r, i) => {
      if (r.utterance !== examples[i].utterance) throw new Error(`${path}: row ${i} does not match the test example`);
    });
    preds = rows.map((r) => r.pred);
  }
  const rows = examples.map((ex, i) => {
    const before = replay(ex.scene_before, []);
    return compare(replay(ex.scene_before, goldLines(ex)), replay(ex.scene_before, preds[i]), before);
  });
  const t = sum(rows);
  const [lo, hi] = bootstrap(rows);
  const exact = rows.filter((r) => r.fp === 0 && r.fn === 0).length;
  const name = path.split("/").pop();
  console.log(`${name.padEnd(24)} F1 ${(100 * f1(t)).toFixed(0).padStart(3)}%  [${(100 * lo).toFixed(0)}-${(100 * hi).toFixed(0)}]` +
    `  P ${(100 * t.tp / Math.max(t.tp + t.fp, 1)).toFixed(0).padStart(3)}%  R ${(100 * t.tp / Math.max(t.tp + t.fn, 1)).toFixed(0).padStart(3)}%` +
    `  scene exact ${String(exact).padStart(3)}/${examples.length}   (tp ${t.tp}, fp ${t.fp}, fn ${t.fn})` +
    (dropped.length ? `  dropped: ${dropped.join(" | ")}` : ""));
}
