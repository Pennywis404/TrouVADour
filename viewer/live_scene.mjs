import { Scene } from "./interpreter.js";

const COMMIT = /^commit ([a-z][a-z0-9_]*(?:\s*,\s*[a-z][a-z0-9_]*)*)$/;

function checkParents(scene) {
  for (const object of scene.objects.values()) {
    const ancestors = new Set();
    for (let current = object; current; current = scene.objects.get(current.parent)) {
      if (ancestors.has(current.id)) throw new Error(`Parent cycle at ${current.id}`);
      ancestors.add(current.id);
    }
  }
}

function applyLine(scene, line, state = "ghost") {
  if (typeof line !== "string") throw new TypeError("Scene edits must be strings");
  const commit = line.match(COMMIT);
  if (commit) scene.commit(commit[1].split(",").map((id) => id.trim()));
  else if (!scene.apply(line, state)) throw new Error(`Cannot parse edit: ${line}`);
  // isHidden() walks parents without a cycle guard; check before geometry queries
  // and before another edit can call descendants(), shift(), or bbox().
  checkParents(scene);
}

function checkGeometry(scene) {
  const finitePoint = (point) => Array.isArray(point) && point.length === 3 && point.every(Number.isFinite);
  for (const item of scene.drawables()) {
    if (!finitePoint(item.center)) throw new Error(`Non-finite geometry at ${item.id}`);
  }
  const bounds = scene.sceneBox();
  if (bounds && (!finitePoint(bounds.min) || !finitePoint(bounds.max))) {
    throw new Error("Non-finite scene bounds");
  }
}

/** Replay a candidate separately so a rejected prediction cannot mutate the live scene. */
export function replayLiveEdit(sceneBefore, acceptedLines, line) {
  const scene = new Scene();
  for (const initial of sceneBefore) applyLine(scene, initial, "solid");
  // Match live mode: `last` refers to the initial scene's last object and is not
  // changed by streamed creates while that scene is frozen.
  scene.frozen = true;
  const lines = [...acceptedLines, line];
  for (const edit of lines) applyLine(scene, edit);
  checkGeometry(scene);
  return { scene, lines };
}
