// Interpreter for edit language v0.3 (data-gen/spec_v0.3.md).
// Applies edit lines to a scene model; no rendering here, so it runs in the
// browser and in Node. Positions are bounding-box centres, in meters:
// x = right, y = up, z = front (towards the viewer).

const ID = "[a-z][a-z0-9_]*";
const CREATE = new RegExp(`^\\+ (${ID}): ([a-z_]+)((?: [a-z_]+=\\S+)*)$`);
const DELETE = new RegExp(`^- (${ID})$`);
const MOVE = new RegExp(`^move (${ID}) dir=([a-z]+) by=(\\S+)$`);
const SET = new RegExp(`^(revise )?(${ID})\\.([a-z_]+)(=|\\+=|-=|\\*=)(\\S+)$`);
const MARKER = /‹(\d+|commit)›/g;

const NUMERIC = new Set(["w", "h", "d", "r", "r_top", "rotate", "scale", "spacing", "n", "floors"]);
const SIZE_KEYS = new Set(["w", "h", "d", "r", "r_top", "floors", "scale"]);
const DIRS = { up: [0, 1, 0], down: [0, -1, 0], left: [-1, 0, 0], right: [1, 0, 0], front: [0, 0, 1], back: [0, 0, -1] };
const DEFAULTS = {
  box: { w: 1, h: 1, d: 1 }, cylinder: { r: 0.5, h: 1 }, sphere: { r: 0.5 }, plane: { w: 4, d: 4 },
  extrude: { profile: "gable", w: 4, d: 4 }, group: {}, repeat: { n: 2, dir: "right", spacing: 0 },
  house: { w: 8, d: 8, floors: 1, roof: "gable" }, tree: { h: 4, kind: "round" },
  window: { w: 1.2, h: 1.4 }, door: { w: 1, h: 2 }, table: { w: 1.5, d: 0.9 }, chair: {},
};

const add = (a, b) => a.map((v, i) => v + b[i]);
const sub = (a, b) => a.map((v, i) => v - b[i]);

function parseKv(rest) {
  const kv = {};
  for (const pair of rest.trim().split(/\s+/).filter(Boolean)) {
    const i = pair.indexOf("=");
    kv[pair.slice(0, i)] = pair.slice(i + 1);
  }
  return kv;
}

function value(key, raw) {
  return NUMERIC.has(key) ? parseFloat(raw) : raw;
}

/** Size [w, h, d] of a single (non-group, non-repeat) object, scale included. */
export function baseSize(brick, p) {
  const s = p.scale ?? 1;
  let size;
  switch (brick) {
    case "box": size = [p.w, p.h, p.d]; break;
    case "cylinder": { const r = Math.max(p.r, p.r_top ?? p.r); size = [2 * r, p.h, 2 * r]; break; }
    case "sphere": size = [2 * p.r, 2 * p.r, 2 * p.r]; break;
    case "plane": size = [p.w, 0.05, p.d]; break;
    case "extrude": size = [p.w, p.w * 0.4, p.d]; break;
    case "house": size = [p.w, p.floors * 3 + (p.roof === "flat" ? 0.3 : p.w * 0.4), p.d]; break;
    case "tree": size = [p.h * 0.5, p.h, p.h * 0.5]; break;
    case "window": size = [p.w, p.h, 0.1]; break;
    case "door": size = [p.w, p.h, 0.12]; break;
    case "table": size = [p.w, 0.75, p.d]; break;
    case "chair": size = [0.5, 0.9, 0.5]; break;
    default: size = [1, 1, 1];
  }
  return size.map((v) => (Number.isFinite(v) ? v : 1) * s);
}

export class Scene {
  constructor() {
    this.objects = new Map(); // id -> object, in creation order
    this.last = null;
    this.frozen = false;
    this.log = [];
  }

  resolve(id) { return id === "last" ? this.last : id; }
  get(id) { return this.objects.get(this.resolve(id)); }
  children(id) { return [...this.objects.values()].filter((o) => o.parent === id); }

  descendants(id) {
    const out = [];
    for (const c of this.children(id)) out.push(c, ...this.descendants(c.id));
    return out;
  }

  isHidden(obj) {
    for (let o = obj; o; o = o.parent ? this.objects.get(o.parent) : null) if (o.hiddenBy) return true;
    return false;
  }

  /** Axis-aligned bounding box {min, max} of an object, groups and repeats included. */
  bbox(obj) {
    if (obj.brick === "repeat") {
      const tmpl = this.objects.get(obj.of);
      if (!tmpl) return { min: obj.pos, max: obj.pos };
      const half = this.size(tmpl).map((v) => v / 2);
      return union([this.bbox(tmpl), ...obj.copies.map((c) => ({ min: sub(c, half), max: add(c, half) }))]);
    }
    if (obj.brick === "group") {
      const kids = this.children(obj.id);
      if (!kids.length) return { min: sub(obj.pos, [0.25, 0.25, 0.25]), max: add(obj.pos, [0.25, 0.25, 0.25]) };
      return union(kids.map((k) => this.bbox(k)));
    }
    const half = baseSize(obj.brick, obj.p).map((v) => v / 2);
    return { min: sub(obj.pos, half), max: add(obj.pos, half) };
  }

  size(obj) { const b = this.bbox(obj); return sub(b.max, b.min); }
  center(obj) { const b = this.bbox(obj); return b.min.map((v, i) => (v + b.max[i]) / 2); }

  /** Union bbox of everything drawn, optionally ignoring one object. */
  sceneBox(skip) {
    const boxes = [...this.objects.values()]
      .filter((o) => o !== skip && !o.parent && !this.isHidden(o))
      .map((o) => this.bbox(o));
    return boxes.length ? union(boxes) : null;
  }

  /** Move an object (and its children, and its repeat copies) by delta. */
  shift(obj, delta) {
    obj.pos = add(obj.pos, delta);
    if (obj.copies) obj.copies = obj.copies.map((c) => add(c, delta));
    if (obj.brick === "repeat") {
      if (obj.base) obj.base = add(obj.base, delta);
      const tmpl = this.objects.get(obj.of);
      if (tmpl) this.shift(tmpl, delta); // the template is part of the repeat (v0.3.1)
    }
    for (const c of this.children(obj.id)) this.shift(c, delta);
  }

  setCenter(obj, center) { this.shift(obj, sub(center, this.center(obj))); }

  warn(msg) { this.log.push(msg); }

  // ---- placement -------------------------------------------------------

  freePlace(obj) {
    const [w, h] = baseSize(obj.brick, obj.p);
    if (obj.parent && this.objects.get(obj.parent)) {
      const pb = this.bbox(this.objects.get(obj.parent));
      obj.pos = [(pb.min[0] + pb.max[0]) / 2, pb.min[1] + h / 2, (pb.min[2] + pb.max[2]) / 2];
      return;
    }
    const box = this.sceneBox(obj);
    obj.pos = box ? [box.max[0] + 1 + w / 2, h / 2, (box.min[2] + box.max[2]) / 2] : [0, h / 2, 0];
  }

  /** Where an object of size [w,h,d] goes for an `at=` relation (single object). */
  relationPos(rel, args, dist, [w, h, d]) {
    const targets = args.map((a) => this.get(a)).filter(Boolean);
    if (!targets.length) { this.warn(`relation ${rel}: unknown object ${args.join(",")}`); return null; }
    const b = union(targets.map((t) => this.bbox(t)));
    const c = b.min.map((v, i) => (v + b.max[i]) / 2);
    const ground = b.min[1] + h / 2;
    switch (rel) {
      case "left_of": return [b.min[0] - dist - w / 2, ground, c[2]];
      case "right_of": case "near": case "against": return [b.max[0] + dist + w / 2, ground, c[2]];
      case "front_of": return [c[0], ground, b.max[2] + dist + d / 2];
      case "behind": return [c[0], ground, b.min[2] - dist - d / 2];
      case "above": return [c[0], b.max[1] + dist + h / 2, c[2]];
      case "below": return [c[0], b.min[1] - dist - h / 2, c[2]];
      case "center": case "around": case "corners": return [c[0], ground, c[2]];
      case "between": {
        const [p, q] = targets.map((t) => this.center(t));
        return [(p[0] + q[0]) / 2, ground, (p[2] + q[2]) / 2];
      }
      default: this.warn(`relation ${rel}: not supported`); return null;
    }
  }

  placeAt(obj, value) {
    const m = value.match(/^([a-z_]+)\((.*)\)$/);
    if (!m) { this.warn(`at=${value}: cannot parse`); return; }
    const rel = m[1];
    let args = m[2].split(",").filter(Boolean);
    let dist = rel === "near" ? 1 : 0;
    if (args.length > 1 && /^\d+(\.\d+)?$/.test(args[args.length - 1])) dist = parseFloat(args.pop());
    if (rel === "along") {
      const [oid, side] = args[0].split(".");
      obj.layout = { rel, target: oid, side };
    } else {
      obj.layout = { rel, args, dist };
    }
    if (obj.brick === "repeat") { this.layoutRepeat(obj); return; }
    if (rel === "along") {
      const t = this.get(obj.layout.target);
      if (!t) { this.warn(`along: unknown object ${obj.layout.target}`); return; }
      this.setCenter(obj, this.facePos(t, obj.layout.side, this.size(obj), obj.brick));
      return;
    }
    const pos = this.relationPos(rel, args, dist, this.size(obj));
    if (pos) this.setCenter(obj, pos);
  }

  facePos(target, face, [w, h, d], brick) {
    const b = this.bbox(target);
    const c = b.min.map((v, i) => (v + b.max[i]) / 2);
    const y = brick === "door" ? b.min[1] + h / 2 : c[1];
    switch (face) {
      case "top": return [c[0], b.max[1] + h / 2, c[2]];
      case "front": return [c[0], y, b.max[2] + d / 2];
      case "back": return [c[0], y, b.min[2] - d / 2];
      case "left": return [b.min[0] - d / 2, y, c[2]];
      case "right": return [b.max[0] + d / 2, y, c[2]];
      default: this.warn(`on: unknown face ${face}`); return c;
    }
  }

  placeOn(obj, value) {
    const [oid, face] = value.split(".");
    const t = this.get(oid);
    if (!t) { this.warn(`on=${value}: unknown object`); return; }
    obj.faceRot = face === "left" || face === "right" ? 90 : 0;
    this.setCenter(obj, this.facePos(t, face, this.size(obj), obj.brick));
  }

  /** Recompute a repeat: the template takes the first of the n positions (v0.3.1). */
  layoutRepeat(rep) {
    this.computeRepeat(rep);
    const tmpl = this.objects.get(rep.of);
    if (!tmpl || !rep.copies.length) return;
    this.setCenter(tmpl, rep.copies[0]);
    rep.copies = rep.copies.slice(1);
  }

  /** The n positions of a repeat (template included), stored in rep.copies. */
  computeRepeat(rep) {
    const tmpl = this.objects.get(rep.of);
    if (!tmpl) { this.warn(`repeat ${rep.id}: unknown template ${rep.of}`); rep.copies = []; return; }
    const [w, h, d] = this.size(tmpl);
    const n = Math.max(1, Math.round(rep.p.n ?? 2));
    const L = rep.layout;
    const t = L && L.rel === "along" ? this.get(L.target) : L && L.args ? this.get(L.args[0]) : null;
    if (L && t && ["corners", "around", "along"].includes(L.rel)) {
      const b = this.bbox(t);
      const c = b.min.map((v, i) => (v + b.max[i]) / 2);
      const ground = b.min[1] + h / 2;
      if (L.rel === "corners") {
        const cs = [[b.min[0], b.min[2]], [b.max[0], b.min[2]], [b.min[0], b.max[2]], [b.max[0], b.max[2]]];
        rep.copies = Array.from({ length: n }, (_, i) => [cs[i % 4][0], ground, cs[i % 4][1]]);
      } else if (L.rel === "around") {
        const R = Math.max(b.max[0] - b.min[0], b.max[2] - b.min[2]) / 2 + Math.max(w, d) / 2 + 0.5;
        rep.copies = Array.from({ length: n }, (_, i) => {
          const a = (2 * Math.PI * i) / n;
          return [c[0] + R * Math.cos(a), ground, c[2] + R * Math.sin(a)];
        });
      } else {
        const side = L.side;
        const flat = Math.min(w, d) < 0.3;
        const y = flat ? c[1] : ground;
        const along = side === "front" || side === "back" ? 0 : 2;
        const len = b.max[along] - b.min[along];
        rep.copies = Array.from({ length: n }, (_, i) => {
          const pos = [c[0], y, c[2]];
          pos[along] = b.min[along] + (len * (i + 0.5)) / n;
          if (side === "front") pos[2] = b.max[2] + d / 2 + 0.02;
          if (side === "back") pos[2] = b.min[2] - d / 2 - 0.02;
          if (side === "left") pos[0] = b.min[0] - w / 2 - 0.02;
          if (side === "right") pos[0] = b.max[0] + w / 2 + 0.02;
          return pos;
        });
      }
      return;
    }
    // linear: from a base position along dir
    let base = rep.base ?? this.center(tmpl);
    if (L && L.args) {
      const pos = this.relationPos(L.rel, L.args, L.dist, [w, h, d]);
      if (pos) base = pos;
    }
    rep.base = base;
    const dir = DIRS[rep.p.dir] ?? DIRS.right;
    const extent = Math.abs(dir[0]) * w + Math.abs(dir[1]) * h + Math.abs(dir[2]) * d;
    const step = extent + (rep.p.spacing ?? 0);
    rep.copies = Array.from({ length: n }, (_, i) => add(base, dir.map((v) => v * step * i)));
  }

  // ---- edits -----------------------------------------------------------

  create(id, brick, kv, state) {
    if (this.objects.has(id)) { this.warn(`create ${id}: id already exists`); return; }
    if (brick === "copy" || brick === "mirror") { this.duplicate(id, brick, kv, state); return; }
    if (!(brick in DEFAULTS)) { this.warn(`create ${id}: unknown brick ${brick}`); return; }
    const p = { ...DEFAULTS[brick] };
    for (const [k, v] of Object.entries(kv)) if (!["at", "on", "in", "of"].includes(k)) p[k] = value(k, v);
    const obj = { id, brick, p, parent: kv.in ? this.resolve(kv.in) : null, pos: [0, 0, 0], state };
    this.objects.set(id, obj);
    if (brick === "repeat") {
      const tmpl = this.get(kv.of);
      if (tmpl) { tmpl.templateOf = id; obj.of = tmpl.id; } else this.warn(`repeat ${id}: unknown template ${kv.of}`);
      obj.copies = [];
    }
    this.freePlace(obj);
    if (brick === "repeat") this.layoutRepeat(obj); // copies must exist before on= moves them
    if (kv.at) this.placeAt(obj, kv.at);
    else if (kv.on) this.placeOn(obj, kv.on);
    if (!this.frozen && !obj.parent) this.last = id;
  }

  /** copy / mirror: clone the original and its children. */
  duplicate(id, kind, kv, state) {
    const orig = this.get(kv.of);
    if (!orig) { this.warn(`${kind} ${id}: unknown object ${kv.of}`); return; }
    const clone = (o, newId, parent) => {
      const c = structuredClone({ ...o, id: newId, parent, state, templateOf: undefined });
      this.objects.set(newId, c);
      for (const child of this.children(o.id)) clone(child, `${newId}__${child.id}`, newId);
      return c;
    };
    const root = clone(orig, id, orig.parent);
    if (root.brick === "repeat" && this.objects.get(root.of)) {
      const t = clone(this.objects.get(root.of), `${id}__${root.of}`, this.objects.get(root.of).parent);
      t.templateOf = id;
      root.of = t.id;
    }
    for (const [k, v] of Object.entries(kv)) if (!["at", "on", "in", "of", "axis", "across"].includes(k)) root.p[k] = value(k, v);
    if (kind === "mirror") {
      const axis = kv.axis === "z" ? 2 : 0;
      const across = kv.across ? this.get(kv.across) : null;
      const c = across ? this.center(across)[axis] : 0;
      const tmplClone = root.brick === "repeat" ? this.objects.get(root.of) : null;
      for (const o of [root, ...this.descendants(id), ...(tmplClone ? [tmplClone, ...this.descendants(tmplClone.id)] : [])]) {
        o.pos[axis] = 2 * c - o.pos[axis];
        if (o.copies) o.copies = o.copies.map((p) => { const q = [...p]; q[axis] = 2 * c - q[axis]; return q; });
      }
    } else if (!kv.at && !kv.on) {
      this.shift(root, [this.size(orig)[0] + 0.5, 0, 0]); // put the copy next to the original
    }
    if (kv.at) this.placeAt(root, kv.at);
    else if (kv.on) this.placeOn(root, kv.on);
    if (!this.frozen && !root.parent) this.last = id;
  }

  set(id, key, op, raw, revise) {
    const obj = this.get(id);
    if (!obj) { this.warn(`set ${id}.${key}: unknown object`); return; }
    obj.state = "ghost";
    if (revise) obj.flash = true;
    if (key === "at") return this.placeAt(obj, raw);
    if (key === "on") return this.placeOn(obj, raw);
    if (key === "in") { obj.parent = this.resolve(raw); return; }
    const before = this.bbox(obj).min[1];
    let v = value(key, raw);
    if (op !== "=") {
      const cur = obj.p[key] ?? (key === "scale" ? 1 : 0);
      v = op === "+=" ? cur + v : op === "-=" ? cur - v : cur * v;
    }
    obj.p[key] = v;
    if (obj.brick === "repeat") {
      this.layoutRepeat(obj);
      const tmpl = this.objects.get(obj.of);
      if (tmpl) tmpl.state = "ghost";
    }
    if (obj.templateOf && this.objects.get(obj.templateOf)) this.layoutRepeat(this.objects.get(obj.templateOf));
    if (SIZE_KEYS.has(key) && obj.brick !== "repeat") {
      const after = this.bbox(obj).min[1];
      this.shift(obj, [0, before - after, 0]); // keep it resting where it was
    }
  }

  move(id, dir, by) {
    const obj = this.get(id);
    if (!obj) { this.warn(`move ${id}: unknown object`); return; }
    const v = DIRS[dir];
    if (!v) { this.warn(`move ${id}: unknown dir ${dir}`); return; }
    obj.state = "ghost";
    this.shift(obj, v.map((x) => x * by));
  }

  remove(id) {
    const obj = this.get(id);
    if (!obj) { this.warn(`delete ${id}: unknown object`); return; }
    const tmpl = obj.brick === "repeat" ? this.objects.get(obj.of) : null;
    for (const o of [obj, ...this.descendants(obj.id), ...(tmpl ? [tmpl, ...this.descendants(tmpl.id)] : [])]) this.objects.delete(o.id);
    if (this.last === obj.id) this.last = null;
  }

  commit(ids) {
    for (const id of ids) {
      const obj = this.get(id);
      if (!obj) continue;
      const tmpl = obj.brick === "repeat" ? this.objects.get(obj.of) : null;
      for (const o of [obj, ...this.descendants(obj.id), ...(tmpl ? [tmpl, ...this.descendants(tmpl.id)] : [])]) { o.state = "solid"; o.flash = false; }
    }
  }

  /** Apply one line of the edit language. Returns false if it could not be parsed. */
  apply(line, state = "ghost") {
    let m;
    if ((m = line.match(CREATE))) { this.create(m[1], m[2], parseKv(m[3]), state); return true; }
    if ((m = line.match(DELETE))) { this.remove(m[1]); return true; }
    if ((m = line.match(MOVE))) { this.move(m[1], m[2], parseFloat(m[3])); return true; }
    if ((m = line.match(SET))) { this.set(m[2], m[3], m[4], m[5], Boolean(m[1])); return true; }
    this.warn(`cannot parse: ${line}`);
    return false;
  }

  /** Flat list of things to draw: {id, brick, p, center, rotate, state, flash}. */
  drawables() {
    const items = [];
    const emit = (o, offset, state, flash) => {
      if (o.brick === "group") return;
      if (o.brick === "repeat") { this.repeatItems(o, items); return; }
      items.push({ id: o.id, brick: o.brick, p: o.p, center: add(this.center(o), offset),
        rotate: (o.p.rotate ?? 0) + (o.faceRot ?? 0), state: state ?? o.state, flash: flash ?? o.flash });
    };
    for (const o of this.objects.values()) if (!this.isHidden(o)) emit(o, [0, 0, 0]);
    return items;
  }

  repeatItems(rep, items) {
    const tmpl = this.objects.get(rep.of);
    if (!tmpl) return;
    const tc = this.center(tmpl);
    const subtree = [tmpl, ...this.descendants(tmpl.id)].filter((o) => o.brick !== "group" && o.brick !== "repeat");
    for (const c of rep.copies) {
      const offset = sub(c, tc);
      for (const o of subtree) {
        items.push({ id: `${rep.id}/${o.id}`, brick: o.brick, p: { ...o.p, color: rep.p.color ?? o.p.color },
          center: add(this.center(o), offset), rotate: (o.p.rotate ?? 0) + (o.faceRot ?? 0),
          state: rep.state, flash: rep.flash });
      }
    }
  }
}

function union(boxes) {
  return {
    min: [0, 1, 2].map((i) => Math.min(...boxes.map((b) => b.min[i]))),
    max: [0, 1, 2].map((i) => Math.max(...boxes.map((b) => b.max[i]))),
  };
}

/** Split an utterance into words and markers. */
export function tokenize(utterance) {
  const tokens = [];
  for (const part of utterance.split(/(‹(?:\d+|commit)›)/)) {
    const m = part.match(/^‹(\d+|commit)›$/);
    if (m) tokens.push({ type: "marker", key: m[1] });
    else for (const w of part.split(/\s+/).filter(Boolean)) tokens.push({ type: "word", text: w });
  }
  return tokens;
}

/** Steps through one example word by word, applying edits at their markers. */
export class Player {
  constructor(example) {
    this.ex = example;
    this.tokens = tokenize(example.utterance);
    this.reset();
  }

  reset() {
    this.scene = new Scene();
    for (const line of this.ex.scene_before) {
      if (typeof line === "string") this.scene.apply(line, "solid");
    }
    this.scene.frozen = true;
    this.i = 0;
    this.applied = [];
  }

  get done() { return this.i >= this.tokens.length; }

  /** Reveal the next word, then apply the markers that follow it. */
  step() {
    const fired = [];
    let seenWord = false;
    while (this.i < this.tokens.length) {
      const t = this.tokens[this.i];
      if (t.type === "word") {
        if (seenWord) break;
        seenWord = true;
      } else {
        this.fire(t.key);
        fired.push(t.key);
      }
      this.i++;
    }
    return fired;
  }

  fire(key) {
    if (key === "commit") this.scene.commit(this.ex.commit ?? []);
    else if (this.ex.edits?.[key]) this.scene.apply(this.ex.edits[key]);
    this.applied.push(key);
  }

  playAll() { while (!this.done) this.step(); }
}

export { MARKER };
