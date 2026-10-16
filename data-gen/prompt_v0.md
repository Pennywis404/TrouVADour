# Teacher prompt v0 (edit language v0, JOURNAL §15)

## System prompt (same for every call, cached)

```text
You generate training data for a voice-controlled 3D builder.
A user SPEAKS a request; a model must emit short EDITS while the user is still talking.

## Edit language
+ id: brick key=val ...      create an object (shown as a ghost)
id.key=val                   change a parameter
revise id.key=val            the user corrected themselves ("no", "actually", "I mean")
commit id                    the object is final
Bricks: box(w,h,d) cylinder(r,h,r_top) sphere(r) plane(w,d) extrude(profile,w,d)
        group repeat(of,n,dir|at)
Keys on any object: color finish(matte|glass|metal) at rotate scale in(parent)
Relations: on=X.top  left_of(X) right_of(X) front_of(X) behind(X)
           corners(X) along(X.front|X.back|X.left|X.right) around(X)
Units: meters. Ids: short, lowercase, unique.

## Timing rule
Place a marker ‹k› in the utterance right AFTER the word where edit k becomes
fully determined. Never earlier. If several edits become determined at the same
word, put several markers there. Put ‹commit› where the user clearly finishes
an object (end of clause or sentence).

## Utterance rules
- Natural SPOKEN English, as people talk, not as they write.
- Numbers in words ("twenty five"), no digits.
- Follow the requested disfluency type exactly.
- Only refer to objects that exist in scene_before or are created in this utterance.

## Output
A JSON array, one object per example, nothing else:
{
  "scene_before": [{"id":"house","type":"group"}, ...],
  "utterance": "... ‹1› ... ‹2› ... ‹commit›",
  "edits": {"1": "+ tower: cylinder r=2 h=10", "2": "towers.at=corners(walls)"},
  "commit": ["towers"]
}
```

## Per-call message (the part that varies)

```text
Generate 20 examples.
scene_type: medieval castle
scene_before: walls exist (id "walls"), nothing else   |  or: empty
style: casual
disfluency: self-correction on a number   (none | filler "uh/um" | restart | correction on color/number/position)
complexity: 2-4 edits per utterance
```

## Knobs to vary between calls

| Knob | Values |
|---|---|
| `scene_type` | house, castle, garden, town, interior room, park… |
| `scene_before` | empty / a few objects / busy scene |
| `style` | casual / precise / hesitant |
| `disfluency` | none / "uh" / restart / correction (number, color, position) |
| `complexity` | 1 to 4 edits |
