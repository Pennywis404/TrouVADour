# Edit language v0.2

What the model writes live, and what the training data is annotated in.
v0 → v0.1 fixes the 9 gaps found by the pilot (JOURNAL §15, `pilot/`).
v0.1 → v0.2 adds what the Minecraft seeds showed (`data/seeds/minecraft_msdc.jsonl`):
`copy`, `mirror`, `last`, `near` (see "Changes from v0.1" at the end).

## Lines

```
+ id: brick key=val …       create (ghost)
- id                        delete
id.key=val                  set a value
id.key+=val  -=  *=         relative change (numeric keys only)
revise id.key=val           fix its own ghost after "no", "actually", "I mean", "sorry"
commit id                   make solid
```

`<wait>` is not written in the annotations: a word without a marker means wait.

## Bricks

**Primitives**

| Brick | Keys |
|---|---|
| `box` | `w h d` |
| `cylinder` | `r h r_top` (cone: `r_top=0`) |
| `sphere` | `r` |
| `plane` | `w d` |
| `extrude` | `profile w d`, `profile` ∈ gable · shed · arch |

**Structure**

| Brick | Keys |
|---|---|
| `group` | — |
| `repeat` | `of n dir spacing`; `dir` ∈ up · down · left · right · front · back; `n ≥ 2`; only the copies are drawn, not the template; default spacing = copies touching |
| `copy` | `of`; one copy of X with all its values (then move it with `at`); "another", "one more", "the same" |
| `mirror` | `of axis across`; a mirrored copy of X; `axis` = x (left ↔ right) or z (front ↔ back); mirrored across the centre of `across` (default: world origin); "the other side", "make the right side mirror the left" |

**Library** (built from primitives by the interpreter; used like any brick)

| Brick | Keys |
|---|---|
| `house` | `w d floors roof` (`roof` ∈ gable · flat) |
| `tree` | `h kind` (`kind` ∈ round · pine) |
| `window` | `w h` |
| `door` | `w h` |
| `table` | `w d` |
| `chair` | — |

Primitives stay available: the library makes common objects one line, it
doesn't limit what can be built.

## Keys on any object

| Key | Value |
|---|---|
| `color` | a CSS color name (`red`, `darkgreen`, `lightgrey`…), three.js accepts them directly |
| `finish` | matte · glass · metal · wood · stone |
| `rotate` | degrees around the vertical axis |
| `scale` | factor |
| `in` | parent id (the object moves with its parent) |
| `on` | `X.top` · `X.front` · `X.back` · `X.left` · `X.right` (attached to a face of X) |
| `at` | a relation (below) |

## Relations (values of `at`)

```
left_of(X)  right_of(X)  front_of(X)  behind(X)  above(X)  against(X)
center(X)   between(X,Y) corners(X)   around(X)  along(X.front|back|left|right)
near(X)
```

- `X` can be a list: `behind(house1,house2)`. `between` takes exactly 2.
- Frame: **world axes**. Front = towards the starting camera (+z), right = +x,
  up = +y. Exception: `on=X.face` uses the object's own faces.

## Values

Meters. Decimal numbers. Ids: lowercase `[a-z][a-z0-9_]*`, unique.

`last` is a reserved id: the most recently created object ("the one you just
placed", "the last one"). It can be used anywhere an id can: `last.color=red`,
`at=left_of(last)`, `- last`.

## Referring to existing objects

"the desk closest to the door", "the tall tower", "the left one": the model
**resolves** these to an id using the scene state, and writes the id. There
is no "closest" relation for references; resolving them is part of what the
model learns (Sr3D/Nr3D-style phrases are good seeds for it).

## Scene state (model input)

Written **in the same language**, one `+` line per existing object, with its
current values, so relative changes ("lower by two") are possible:

```
+ walls: box w=40 h=6 d=1.5 color=grey
+ house1: house w=8 d=8 floors=2
```

## Timing rules

1. Create an object as soon as its **type** is known; unknown values get
   defaults. Each later detail is its own edit, at the word that gives it.
2. A correction **before** the edit is emitted → emit the final value directly,
   no `revise`.
3. "no / actually / I mean / sorry" **after** emission → `revise` (same kind
   of object), or `- id` then `+ …` (different kind).
4. More detail ("a big one", "make it blue") → a plain set, not `revise`.
5. Vague quantity ("some", "a few") → `n=3`.
6. `‹commit›` at the end of the clause or sentence that finishes an object.

## Changes from v0

| Gap (pilot) | v0.1 |
|---|---|
| no delete (#82) | `- id` |
| missing relations (#26, #61, #70, #100) | `center` `between` `above` `against`; `on=X.face` |
| several objects (#90) | lists in relations |
| relative changes (#40, #54) | `+= -= *=`; scene state with values |
| one object, two forms; tree = 4 lines (#1/#6, #41, #49) | library: house, tree, window, door, table, chair |
| undefined values | profile, dir, rotate (degrees), CSS colors, finish wood/stone |
| repeat incomplete (#38) | `spacing`, `n ≥ 2`, template not drawn |
| ambiguous timing (#27, #96) | timing rules 1–6 |
| orientation | world axes, except `on=X.face` |

## Changes from v0.1

| Seen in the Minecraft seeds | v0.2 |
|---|---|
| "another", "one more", "the same" (copy: 1,064 seeds) | `+ id: copy of=X` |
| "the other side", "mirror the left" (mirror: 288) | `+ id: mirror of=X axis=x\|z across=Y` |
| "the one you just placed", "the last one" (recency: 235) | reserved id `last` |
| "close to the door" (placement) | relation `near(X)` |
| "the desk closest to the door" (reference, Sr3D) | no new syntax: the model resolves it to an id |
