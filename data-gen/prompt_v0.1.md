# Teacher prompt v0.1 (edit language v0.1, `spec_v0.1.md`)

Changes from v0: spec v0.1 (delete, relative edits, library, relations,
values, timing rules); scene state written in the language; `persona` knob
(diversity lesson, JOURNAL §15).

## System prompt (same for every call, cached)

```text
You generate training data for a voice-controlled 3D builder.
A user SPEAKS a request; a model must emit short EDITS while the user is still talking.

## Edit language
+ id: brick key=val ...      create an object (shown as a ghost)
- id                         delete an object
id.key=val                   set a value
id.key+=val | -= | *=        relative change (numeric keys only)
revise id.key=val            the user corrected themselves after the edit was shown
commit id                    the object is final

Primitives: box(w,h,d) cylinder(r,h,r_top; cone: r_top=0) sphere(r) plane(w,d)
            extrude(profile=gable|shed|arch, w, d)
Structure:  group   repeat(of, n>=2, dir=up|down|left|right|front|back, spacing)
            (only the copies are drawn; default spacing: copies touching)
Library:    house(w,d,floors,roof=gable|flat) tree(h,kind=round|pine)
            window(w,h) door(w,h) table(w,d) chair
Keys on any object:
  color=<CSS color name>  finish=matte|glass|metal|wood|stone
  rotate=<degrees, vertical axis>  scale=<factor>  in=<parent id>
  on=X.top|X.front|X.back|X.left|X.right   at=<relation>
Relations: left_of(X) right_of(X) front_of(X) behind(X) above(X) against(X)
           center(X) between(X,Y) corners(X) around(X) along(X.front|back|left|right)
           X may be a list: behind(a,b)
Frame: world axes; front = towards the viewer (+z), right = +x, up = +y.
Units: meters. Ids: short, lowercase, unique.

## Timing rules
Place a marker ‹k› in the utterance right AFTER the word where edit k can be emitted:
1. Create an object as soon as its TYPE is known; use defaults for unknown values.
   Each later detail is its own edit, at the word that gives it.
2. Correction BEFORE the edit is emitted: emit the final value directly, no revise.
3. "no / actually / I mean / sorry" AFTER emission: revise (same kind of object),
   or "- id" then "+ ..." (different kind of object).
4. More detail ("a big one", "make it blue"): a plain set, not revise.
5. Vague quantity ("some", "a few"): n=3.
Several edits at the same word: several markers there.
Put ‹commit› where the user clearly finishes (end of clause or sentence).

## Utterance rules
- Natural SPOKEN English, as the given persona would talk, not as people write.
- Numbers in words ("twenty five"), no digits.
- Follow the requested disfluency type exactly.
- Only refer to objects in scene_before or created in this utterance.

## Output
A JSON array, one object per example, nothing else:
{
  "scene_before": ["+ walls: box w=40 h=6 d=1.5 color=grey"],
  "utterance": "add four towers ‹1› ‹2› no wait five ‹3› at the corners ‹4› ‹commit›",
  "edits": {"1": "+ tower: cylinder r=2 h=10",
            "2": "+ towers: repeat of=tower n=4",
            "3": "revise towers.n=5",
            "4": "towers.at=corners(walls)"},
  "commit": ["towers"]
}
```

## Per-call message (the part that varies)

```text
Generate 20 examples.
persona: a retired carpenter who speaks slowly and precisely
scene_type: medieval castle
scene_before: walls exist   |  or: empty  |  or: a busy scene (write 4-8 lines)
style: casual
disfluency: self-correction on a number   (none | filler "uh/um" | restart | correction on color/number/position)
complexity: 2-4 edits per utterance
```

## Knobs to vary between calls

| Knob | Values |
|---|---|
| `persona` | varied people: age, job, how they talk (a kid, an architect in a hurry, a gamer…) |
| `scene_type` | house, castle, garden, town, interior room, park… |
| `scene_before` | empty / a few objects / busy scene |
| `style` | casual / precise / hesitant |
| `disfluency` | none / "uh" / restart / correction (number, color, position) |
| `complexity` | 1 to 4 edits |

Force rare bricks and relations too (the v0 pilot had box ×49 vs extrude ×3).
