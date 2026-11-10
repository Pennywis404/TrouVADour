import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import test from "node:test";

import { replayLiveEdit } from "./live_scene.mjs";

test("valid create, revise and commit replay without changing their inputs", () => {
  const before = ["+ base: box w=2 h=2 d=2"];
  const accepted = ["+ house1: house color=yellow", "revise house1.color=blue"];
  const beforeCopy = [...before];
  const acceptedCopy = [...accepted];
  const { scene, lines } = replayLiveEdit(before, accepted, "commit house1");

  assert.equal(scene.get("house1").p.color, "blue");
  assert.equal(scene.get("house1").state, "solid");
  assert.equal(scene.get("house1").flash, false);
  assert.equal(scene.get("base").state, "solid");
  assert.equal(scene.last, "base");
  assert.equal(scene.frozen, true);
  assert.deepEqual(lines, [...accepted, "commit house1"]);
  assert.notEqual(lines, accepted);
  assert.deepEqual(before, beforeCopy);
  assert.deepEqual(accepted, acceptedCopy);
});

test("self-referencing repeat is rejected and a later valid edit still works", () => {
  const accepted = ["+ house1: house color=yellow"];
  const previous = replayLiveEdit([], [], accepted[0]);
  const previousDrawables = previous.scene.drawables();

  assert.throws(() => replayLiveEdit([], accepted, "+ x: repeat of=x n=2"));
  assert.deepEqual(accepted, ["+ house1: house color=yellow"]);
  assert.deepEqual(previous.scene.drawables(), previousDrawables);
  assert.equal(previous.scene.objects.has("x"), false);

  const next = replayLiveEdit([], accepted, "+ tree1: tree h=3");
  assert.equal(next.scene.objects.has("tree1"), true);
  assert.equal(next.scene.objects.has("x"), false);
  assert.equal(next.lines.length, 2);
});

test("parent cycles fail before any unguarded geometry walk can hang", () => {
  // Isolate the regression: a missing guard must fail the test by timeout rather
  // than leave Node's test runner stuck inside isHidden(). No models are loaded.
  const moduleUrl = new URL("./live_scene.mjs", import.meta.url).href;
  const child = spawnSync(process.execPath, ["--input-type=module", "-e", `
    import assert from "node:assert/strict";
    import { replayLiveEdit } from ${JSON.stringify(moduleUrl)};
    const accepted = ["+ a: box", "+ b: box in=a"];
    assert.throws(() => replayLiveEdit([], accepted, "a.in=b"), /Parent cycle/);
    assert.throws(() => replayLiveEdit([], ["+ a: box"], "a.in=a"), /Parent cycle/);
  `], { timeout: 3000, encoding: "utf8" });

  assert.equal(child.error, undefined, child.error?.message);
  assert.equal(child.status, 0, child.stderr);
});

test("unparseable edits and malformed commits are rejected", () => {
  assert.throws(() => replayLiveEdit([], [], "make a house"), /Cannot parse/);
  assert.throws(() => replayLiveEdit([], [], "commit"), /Cannot parse/);
  assert.throws(() => replayLiveEdit([], [], "commit house1,"), /Cannot parse/);
});

test("non-finite geometry is rejected before reaching the renderer", () => {
  assert.throws(() => replayLiveEdit([], [], "+ x: box scale=Infinity"), /Non-finite/);
});
