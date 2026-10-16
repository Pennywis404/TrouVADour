"""Validate teacher examples written in edit language v0.3 (spec_v0.3.md).

Usage: python3 validate.py pilot/*.json

A batch file is {"request": {...}, "examples": [...]}; "request" is optional.
scene_before is a list of "+ id: brick ..." lines (v0.2+). The v0 pilot format
({"id", "type"}) is still accepted so old batches can be re-checked.

Errors (example rejected): JSON shape, edit syntax, unknown brick/key, bad
value, unknown object, marker/edit mismatch, digits in the utterance.
Warnings (example kept): request not followed (complexity, disfluency).
Does NOT check that the edits match the meaning of the sentence: that needs
a human or the interpreter.
"""
import json
import re
import sys
from collections import Counter

BRICK_KEYS = {
    # primitives
    "box": {"w", "h", "d"},
    "cylinder": {"r", "h", "r_top"},
    "sphere": {"r"},
    "plane": {"w", "d"},
    "extrude": {"profile", "w", "d"},
    # structure
    "group": set(),
    "repeat": {"of", "n", "dir", "spacing"},
    "copy": {"of"},
    "mirror": {"of", "axis", "across"},
    # library
    "house": {"w", "d", "floors", "roof"},
    "tree": {"h", "kind"},
    "window": {"w", "h"},
    "door": {"w", "h"},
    "table": {"w", "d"},
    "chair": set(),
}
COMMON_KEYS = {"color", "finish", "at", "rotate", "scale", "in", "on"}
NUMERIC = {"w", "h", "d", "r", "r_top", "rotate", "scale", "spacing"}
ENUMS = {
    "finish": {"matte", "glass", "metal", "wood", "stone"},
    "profile": {"gable", "shed", "arch"},
    "roof": {"gable", "flat"},
    "kind": {"round", "pine"},
    "dir": {"up", "down", "left", "right", "front", "back"},
    "axis": {"x", "z"},
}
FACES = {"top", "front", "back", "left", "right"}
SIDES = {"front", "back", "left", "right"}
DISTANCE_RELATIONS = {"left_of", "right_of", "front_of", "behind", "above", "below", "near"}
RELATIONS = DISTANCE_RELATIONS | {"against", "center", "between", "corners", "around", "along"}
CSS_COLORS = set("""
aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue
blueviolet brown burlywood cadetblue chartreuse chocolate coral cornflowerblue cornsilk
crimson cyan darkblue darkcyan darkgoldenrod darkgray darkgreen darkgrey darkkhaki
darkmagenta darkolivegreen darkorange darkorchid darkred darksalmon darkseagreen
darkslateblue darkslategray darkslategrey darkturquoise darkviolet deeppink deepskyblue
dimgray dimgrey dodgerblue firebrick floralwhite forestgreen fuchsia gainsboro ghostwhite
gold goldenrod gray green greenyellow grey honeydew hotpink indianred indigo ivory khaki
lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan
lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon lightseagreen
lightskyblue lightslategray lightslategrey lightsteelblue lightyellow lime limegreen linen
magenta maroon mediumaquamarine mediumblue mediumorchid mediumpurple mediumseagreen
mediumslateblue mediumspringgreen mediumturquoise mediumvioletred midnightblue mintcream
mistyrose moccasin navajowhite navy oldlace olive olivedrab orange orangered orchid
palegoldenrod palegreen paleturquoise palevioletred papayawhip peachpuff peru pink plum
powderblue purple rebeccapurple red rosybrown royalblue saddlebrown salmon sandybrown
seagreen seashell sienna silver skyblue slateblue slategray slategrey snow springgreen
steelblue tan teal thistle tomato turquoise violet wheat white whitesmoke yellow yellowgreen
""".split())

ID = r"[a-z][a-z0-9_]*"
CREATE = re.compile(rf"^\+ ({ID}): ([a-z_]+)((?: [a-z_]+=\S+)*)$")
DELETE = re.compile(rf"^- ({ID})$")
MOVE = re.compile(rf"^move ({ID}) dir=([a-z]+) by=(\S+)$")
SET = re.compile(rf"^(revise )?({ID})\.([a-z_]+)(=|\+=|-=|\*=)(\S+)$")
REL = re.compile(rf"^([a-z_]+)\(([^()]*)\)$")
MARKER = re.compile(r"‹(\d+|commit)›")
CUES = re.compile(r"\b(no|sorry|actually|i mean|wait|scratch that)\b")
FILLERS = re.compile(r"\b(uh|um)\b")
NUMERIC_REVISE = re.compile(r"\.(w|h|d|r|r_top|n|floors|scale|rotate|spacing)=")
COLOR_POS_REVISE = re.compile(r"\.(color|at|on|finish)=")

usage = Counter()  # coverage: bricks, keys, relations, commands actually used


class Scene:
    """Objects known so far: id -> brick.

    `last` = the last object of the scene when the utterance starts; freeze()
    is called after scene_before, so the model's own ghosts never become `last`.
    """

    def __init__(self):
        self.objects, self.last, self.frozen = {}, None, False

    def resolve(self, oid):
        return self.last if oid == "last" else oid

    def has(self, oid):
        return self.resolve(oid) in self.objects

    def add(self, oid, brick):
        self.objects[oid] = brick
        if not self.frozen:
            self.last = oid

    def freeze(self):
        self.frozen = True

    def remove(self, oid):
        oid = self.resolve(oid)
        self.objects.pop(oid, None)
        if self.last == oid:
            self.last = None


def check_value(key, val, scene):
    """Return an error string, or None."""
    if key in NUMERIC:
        try:
            float(val)
        except ValueError:
            return f"{key}={val}: not a number"
    elif key in ("n", "floors"):
        low = 2 if key == "n" else 1
        if not val.isdigit() or int(val) < low:
            return f"{key}={val}: not an integer >= {low}"
    elif key in ENUMS:
        if val not in ENUMS[key]:
            return f"{key}={val}: not in {sorted(ENUMS[key])}"
    elif key == "color":
        if val not in CSS_COLORS:
            return f"color={val}: not a CSS color name"
    elif key in ("in", "of", "across"):
        if not scene.has(val):
            return f"{key}={val}: unknown object"
    elif key == "on":
        oid, _, face = val.partition(".")
        if face not in FACES:
            return f"on={val}: expected X.{'|'.join(sorted(FACES))}"
        if not scene.has(oid):
            return f"on={val}: unknown object"
        usage["relation:on"] += 1
    elif key == "at":
        m = REL.match(val)
        if not m or m[1] not in RELATIONS:
            return f"at={val}: unknown relation"
        rel, args = m[1], [a for a in m[2].split(",") if a]
        if rel in DISTANCE_RELATIONS and len(args) > 1 and re.fullmatch(r"\d+(\.\d+)?", args[-1]):
            args = args[:-1]  # optional distance in meters: above(post,2)
        if not args:
            return f"at={val}: no object"
        if rel == "between" and len(args) != 2:
            return f"at={val}: between takes exactly 2 objects"
        if rel == "along":
            if len(args) != 1 or args[0].partition(".")[2] not in SIDES:
                return f"at={val}: expected along(X.front|back|left|right)"
            args = [args[0].partition(".")[0]]
        for a in args:
            if not scene.has(a):
                return f"at={val}: unknown object '{a}'"
        usage[f"relation:{rel}"] += 1
    return None


def check_create(m, scene, where):
    """Validate a parsed '+ id: brick k=v ...'; add it to the scene. Return errors."""
    oid, brick, rest = m[1], m[2], m[3]
    if brick not in BRICK_KEYS:
        return [f"{where} unknown brick '{brick}'"]
    errors = []
    if oid == "last":
        errors.append(f"{where} 'last' is reserved")
    elif oid in scene.objects:
        errors.append(f"{where} id '{oid}' already exists")
    keys = {}
    for kv in rest.split():
        key, val = kv.split("=", 1)
        if key not in BRICK_KEYS[brick] | COMMON_KEYS:
            errors.append(f"{where} key '{key}' not allowed on {brick}")
            continue
        keys[key] = val
        e = check_value(key, val, scene)
        if e:
            errors.append(f"{where} {e}")
    if brick in ("repeat", "copy", "mirror") and "of" not in keys:
        errors.append(f"{where} {brick} needs of=")
    usage[f"brick:{brick}"] += 1
    # a copy or a mirror is an object of the same kind as the original (so it takes its keys)
    original = keys.get("of")
    if brick in ("copy", "mirror") and original and scene.has(original):
        scene.add(oid, scene.objects[scene.resolve(original)])
    else:
        scene.add(oid, brick)
    return errors


def check_edit(line, scene, where):
    m = CREATE.match(line)
    if m:
        return check_create(m, scene, where)
    m = DELETE.match(line)
    if m:
        usage["cmd:delete"] += 1
        if not scene.has(m[1]):
            return [f"{where} delete unknown object '{m[1]}'"]
        scene.remove(m[1])
        return []
    m = MOVE.match(line)
    if m:
        usage["cmd:move"] += 1
        oid, direction, dist = m[1], m[2], m[3]
        if not scene.has(oid):
            return [f"{where} move unknown object '{oid}'"]
        if direction not in ENUMS["dir"]:
            return [f"{where} move dir={direction}: not in {sorted(ENUMS['dir'])}"]
        try:
            float(dist)
        except ValueError:
            return [f"{where} move by={dist}: not a number"]
        return []
    m = SET.match(line)
    if m:
        revise, oid, key, op, val = m[1], m[2], m[3], m[4], m[5]
        usage["cmd:revise" if revise else "cmd:relative" if op != "=" else "cmd:set"] += 1
        if not scene.has(oid):
            return [f"{where} unknown object '{oid}'"]
        brick = scene.objects[scene.resolve(oid)]
        if key not in BRICK_KEYS[brick] | COMMON_KEYS:
            return [f"{where} key '{key}' not allowed on {brick} '{oid}'"]
        if op != "=" and (revise or key not in NUMERIC | {"n", "floors"}):
            return [f"{where} '{op}' only works on a numeric key, without revise"]
        usage[f"key:{key}"] += 1
        e = check_value(key, val, scene)
        return [f"{where} {e}"] if e else []
    return [f"{where} cannot parse: {line}"]


def validate(ex, req):
    errors, warnings = [], []
    for field in ("scene_before", "utterance", "edits", "commit"):
        if field not in ex:
            return [f"missing field '{field}'"], warnings
    scene = Scene()
    before = usage.copy()
    for line in ex["scene_before"]:
        if isinstance(line, dict):  # v0 pilot format
            scene.add(line["id"], line["type"])
            continue
        m = CREATE.match(line)
        errors += check_create(m, scene, "[scene]") if m else [f"[scene] cannot parse: {line}"]
    usage.clear()
    usage.update(before)  # coverage counts edits only, not the scene state
    scene.freeze()
    utt, edits = ex["utterance"], ex["edits"]

    order = [k for k in MARKER.findall(utt) if k != "commit"]
    for k, c in Counter(order).items():
        if c > 1:
            errors.append(f"marker ‹{k}› appears {c} times")
    if set(order) != set(edits):
        errors.append(f"markers {sorted(set(order))} != edits {sorted(edits)}")
    if ("‹commit›" in utt) != bool(ex["commit"]):
        errors.append("‹commit› marker and commit list disagree")
    spoken = MARKER.sub("", utt)
    if re.search(r"\d", spoken):
        errors.append("digits in utterance")

    for k in [k for k in order if k in edits]:  # edits in the order they are emitted
        errors += check_edit(edits[k], scene, f"[{k}]")
    for oid in ex["commit"]:
        if not scene.has(oid):
            errors.append(f"commit '{oid}': unknown object")

    if req:
        lo, hi = req["complexity"]
        if not lo <= len(edits) <= hi:
            warnings.append(f"request: {len(edits)} edits, asked {lo}-{hi}")
        d, low = req["disfluency"], spoken.lower()
        revises = [v for v in edits.values() if v.startswith("revise")]
        if d == "none" and (CUES.search(low) or FILLERS.search(low)):
            warnings.append("request: disfluency 'none' but cue/filler words found")
        if "filler" in d and not FILLERS.search(low):
            warnings.append("request: filler asked, no uh/um")
        if "number" in d and not any(NUMERIC_REVISE.search(r) for r in revises):
            warnings.append("request: number correction asked, no numeric revise")
        if "color or position" in d and not any(COLOR_POS_REVISE.search(r) for r in revises):
            warnings.append("request: color/position correction asked, no such revise")
    return errors, warnings


def main(paths):
    total = passed = 0
    sizes, reasons = [], Counter()
    for path in paths:
        batch = json.load(open(path))
        req = batch.get("request")
        ok = 0
        print(f"\n== {path}" + (f"  ({req['scene_type']}, {req['disfluency']})" if req else ""))
        for i, ex in enumerate(batch["examples"], 1):
            snapshot = usage.copy()
            errors, warnings = validate(ex, req)
            total += 1
            sizes.append(len(json.dumps(ex, ensure_ascii=False)) / 4)  # ~4 chars per token
            if errors:
                usage.clear()
                usage.update(snapshot)  # rejected examples don't count for coverage
                print(f"  #{i:02d} REJECT  {'; '.join(errors)}")
                for e in errors:
                    msg = re.sub(r"^\[\w+\] ", "", e)
                    reason = msg.split(": ", 1)[1] if ": " in msg else msg
                    reasons[re.sub(r"'[^']*'", "X", reason)] += 1
            else:
                ok += 1
            for w in warnings:
                print(f"  #{i:02d} warn    {w}")
        passed += ok
        print(f"  -> {ok}/{len(batch['examples'])} valid")

    print(f"\n== TOTAL: {passed}/{total} valid ({100 * passed / total:.0f}%)")
    print(f"size per example: ~{sum(sizes) / len(sizes):.0f} tokens (chars/4, JSON output only)")
    if reasons:
        print("reject reasons:", dict(reasons.most_common()))
    print("\ncoverage (valid examples):")
    for group in ("brick", "relation", "cmd"):
        items = {k.split(":")[1]: v for k, v in usage.items() if k.startswith(group) and v > 0}
        print(f"  {group:9} {dict(sorted(items.items(), key=lambda x: -x[1]))}")
    used = {k.split(":")[1] for k, v in usage.items() if v > 0}
    print(f"  never used: bricks {sorted(set(BRICK_KEYS) - used)}, relations {sorted(RELATIONS - used - {'on'})}")


if __name__ == "__main__":
    main(sys.argv[1:])
