# Tree recovery investigation — 10 November 2026

**One bounded scene-level development check passes:** the selected causal adapter adds and
commits three trees atop the three existing purple planters, preserving the initial scene.
The trees appear after both speech and WAV completion, so this is not a during-speech success.
The house-and-two-trees request still fails, and a new extended request in a different
synthetic voice also fails. The result does not establish a general fix or a blind benchmark.
The completed class-balanced run and the limits of its manual semantic check are recorded below.

## Evidence and limits

[The 720-adapter control](../data/runs/live/tree-diagnostic-20261110-720-gold-v-ctc.json)
holds the cached acoustic features fixed. Original gold partitions produce the exact house,
right tree, mirrored tree and commit with KV caching either enabled or disabled. Recorded
runtime CTC partitions produce only the yellow house. This is an offline reference control,
not a live result, and reference timestamps never enter the runtime client.

[Offline runtime variants](../data/runs/live/tree-runtime-variants-20261110.json) also fail:
adding the remaining tail to the existing adapter creates an extra mirrored house, and a
one-projector-vector boundary margin creates crates rather than recovering the requested
trees. These inspected-case probes establish sensitivity, not a policy selected on unseen
data. They are not promoted as a successful fix.

For example 31, the frozen-policy tree cut is encoder frames `[38:42]` versus the original
training cut `[38:44]`. The final mirror cut is `[72:74]` versus `[72:80]`, although 93 encoder
frames are available. The continuous corrected final endpoint is 5.840 s, projected to an
exclusive paired-frame endpoint of 5.920 s. The original final reference word ends at
6.320 s, and the original training cut ends at 6.400 s.

These comparisons use original gold partition endpoints as a **reference-cut availability
proxy**. FastConformer has 480 ms of right context: an encoder vector may already encode
later audio. A cut preceding its reference endpoint therefore does not prove that an action
was physically impossible or that the necessary speech was wholly unheard. The retiming
below is a conservative consistency rule, with a possible latency cost.

## Data audit

Counts below concern explicit direct `tree` creations and tree mirrors in trusted edit
labels, rather than every utterance that happens to mention a tree.

| Measure | Original TRAIN | Frozen CTC TRAIN subset | Original VALID | Original fixed DEV |
|---|---:|---:|---:|---:|
| Examples | 1,897 | 720 | 50 | 13 |
| Direct tree-creation examples | 20 | 12 | 1 | 0 |
| Direct tree-creation operations | 21 | 12 | 1 | 0 |
| Tree-mirror examples/operations | 3 | 1 | 0 | 0 |
| House-and-tree creation examples | 4 | 1 | 0 | 0 |

The sole house-and-tree example in the 720 subset subsequently deletes its tree. That
subset has 10,577 word decisions, of which 9,002 are waits. None of its 12 direct tree
creation segments is empty; 11 reach the actual reference word end. The sole paired tree
mirror, `99b3140bcf61c6ad`, is attached to final word “side” and ends 480 ms earlier than its
original training cut. Missing trees are therefore not explained by a general pattern of
zero-vector tree targets. Scarcity, missing compositions and terminal-cut sensitivity are
more concrete findings.

The 720 run's selected step 100 encountered seven tree examples; its sole tree-mirror
example occurred once, at update 66. Its original 13-case DEV operation F1 could not
directly measure tree creation or mirroring because that DEV subset contains neither target.

Two clean original TRAIN compositions were lost to strict recognized-text equality:

- `b28f0a45e107d550`: house → left tree → pine revision. CTC omits “uh”.
- `5f5332ad9184106d`: red barn → tree → left placement and mirrored second tree.
  CTC expands “alright” into “all right”.

Both have empty teacher-warning lists and source families outside every original TEST and
VALID family. They are existing training examples, not rewrites of example 31.

The legitimate held-out tree case is original VALID key `6c0f7fedfc47e4c5`: add small palm
trees atop the existing purple planters, using a tree, repeat and commit. It was excluded
from the fixed 13 solely because CTC drops “uh”. Clean mirror VALID key
`4c7251ecd2906f7f` is already among those 13. Their union gives **14 unique DEV cases**.
There is no original VALID tree-mirror or house-and-tree composition.

## Bounded causal adaptation

[causal_tree_data.py](../audio-bridge/causal_tree_data.py) reads trusted initial scenes and
actions from the original `c5_data.build()` output. For each source operation it records
the original gold frame endpoint and assigns the operation to the earliest observed
acoustic segment whose endpoint reaches that reference cut. Operations retain chronological
order and aggregate when several become available together. CTC may omit fillers or split
words; recognized word text is only a boundary label and is never embedded into the decoder.
Manifest-provided answers and scenes cannot replace trusted targets.

One known-EOF final segment consumes remaining actual frames, bounded to **32 encoder
frames (2.56 s)**. The boundary depends on available audio and that fixed budget, not a gold
timestamp. If any trusted action remains unavailable, data preparation fails rather than
discarding it. The actual 124-case manifest requires at most 24 tail frames and preserves
375 TRAIN operations plus 46 DEV operations.

The new subset contains **110 unique TRAIN examples**: ten clean tree examples from eight
source families and 100 general examples chosen deterministically from 548 eligible clean
general cases. All selected TRAIN families exclude every original TEST and VALID family.
`tree_repeat=10` yields **200 weighted training rows**, half tree rows and half general rows.
The manifest contains **14 unique DEV examples**, including the held-out tree case.

This disjointness applies to the new adaptation subset. The inherited base checkpoint was
already trained on legacy data with source-family overlap; for example, TRAIN contains
three sibling turns from the held-out tree DEV conversation. The experiment cannot be
presented as unseen-family generalization. No example-31 TEST rehearsal is in the new
training subset.

The frozen constant −0.400 s boundary policy is explicitly embedded in the CTC manifest.
The runtime equivalent is opt-in `live_mic.py --flush-audio-tail`, which sends one actual
remaining tail at EOF or capture stop, not at pauses, with `is_audio_tail` metadata and
without adding a recognized word. The decoder still receives acoustic frames, initial
scene and prior outputs. This experimental adapter and tail convention must be tested
together.

Every DEV evaluation records each key, acoustic cuts, gold/predicted lines and operation
sequences in `dev-predictions-step-*.json`. Selection prioritizes tree-case operation F1
ignoring word indices, then general timed edit F1 and loss, while requiring general F1 to
remain at least its own baseline. Complete tree operation-sequence equality is also logged.
All 14 DEV cases are evaluated. Retiming changes decision positions and adds a tail, so
timed F1 from this run must be compared with its own baseline.

## Completed run and real-audio outcomes

The 100-update run completed in **7.7 minutes**, with batch 4, learning rate `1e-5` and DEV
evaluation every 25 updates, warm-starting `adapters/audio-build-ctc720-20261110-a1`.
`adapters/audio-build-causal-tree-20261110-a1` contains the restored **step-75** checkpoint
and a copy of the matching frozen boundary policy. On the same 14 causally retimed DEV
cases, tree-case operation F1 rises from 0 to **0.666667**, global timed operation F1 from
0.024390 to **0.102041**, and general timed F1 from 0.026316 to **0.086957**. Strict exact
word-by-word examples remain **0/14**; the tree operation sequence is not an exact teacher
match either. These metrics differ from the manual geometric criterion below.

All three takes use actual progressive audio, the selected adapter, frozen policy and
opt-in EOF tail. The planter requests start with a deck and three purple planters: four
initial objects. Initial objects do not count as newly generated tree evidence.

| Take prefix under `data/runs/live/` | Outcome | New-tree timing |
|---|---|---|
| `tree-recovery-20261110-house-trees-a1` | Fail: three coincident yellow houses; no trees | No new tree |
| `tree-recovery-20261110-palms-a1` | Pass under the bounded manual/renderer criteria below | Model tree result 5.759756 s; first new-tree render snapshot 5.771168 s |
| `tree-recovery-20261110-palms-long-a1` | Fail: one purple sphere instead of three trees | No new tree |

For the original VALID palm-tree case, the model emits a tree of height 2, a repeat of three
with spacing 2, then a commit. The actual final viewer event contains **seven solid objects**:
the unchanged deck and three planters, plus three trees. Sorted tree x/z centers match the
planters exactly at x = **0, 3, 6**, z = 0. Each tree bottom is y = **0.65**, matching the
planter top. There are no extra objects, mutations to the original four objects, rendering
warnings or rejected edits. Object IDs and an unspoken arbitrary height are not semantic
requirements for this manual check. Botanical palm geometry is not modeled: the renderer
uses its round-tree skin. Passing this bounded criterion does not establish botanical accuracy.

The tree result arrives at **5.759756 s** and the commit result at **6.139455 s**, measured
from client `source.start` using monotonic result timestamps. The corresponding first
new-tree renderer snapshot is **5.771168 s**; the first all-solid snapshot is **6.131168 s**,
using viewer `shown_at_ms` against source-start wall time. Client receipt and renderer
timestamps are distinct evidence. Every one of these events follows the **5.400 s WAV end**
and **4.400 s approximate reference speech end**. Legacy first-geometry counts can include
the supplied deck/planters and must not be used to claim creation while the person is speaking.

The teacher's arbitrary height is 1.5, which differs from the prediction. A separate CPU
interpreter check exposes a label issue: the teacher's height-1.5 tree plus `repeat spacing=2`
places trees at x = **0, 2.75, 5.5**, whereas planters are at **0, 3, 6**. Height 2 produces
the correct alignment under the current size-plus-gap repeat semantics. This check explains
why exact DSL matching and geometric success diverge; it is not substituted for the actual
viewer events used to assess the model take.

The new longer request adds “That would look nice in this little garden” and uses macOS
`say` voice **Daniel**. Its 7.247875 s WAV produces only a purple sphere. Both wording and
voice changed, so this failure cannot be attributed to voice alone. Provenance is in
`data/runs/live/voxscene-palms-long-20261110.json`. The preceding ElevenLabs job, estimated
at 121 credits, failed because of an incomplete/failed payment; no successful generated
ElevenLabs audio or actual successful TTS charge is claimed. The local stock-voice fallback
is recorded separately and uses no cloned voice.

The [complete recorded take](media/voxscene-palms-complete.mp4) preserves the actual UI
capture and original audio. Its [video provenance](../data/runs/live/tree-recovery-20261110-palms-a1-real-model-provenance.json)
records capture intervals, timing and transforms. The ignored
[tree-recovery manifest](../data/runs/live/tree-recovery-20261110-manifest.json) hashes the
selected weights/config/policy, audio, client/server traces, online features, final views,
capture indices and video. It stores actual initial/final viewer events and first-new-tree
snapshots rather than reconstructing the result from scripted edits. Per-take summaries
are retained with the explicit warning that initial geometry is not new-tree evidence.

## Morning handoff

A user-authorized resume automation is scheduled for **11 November at 09:00 Europe/Paris**.
This records a scheduled continuation, not a promise that recovery will be complete then.
The next controlled checks should isolate the two changes made in the failed longer take:

1. Keep the original request words identical and change only the synthetic voice.
2. Keep the voice identical and change only the request wording or meaningful continuation.
3. Preserve the initial scene, selected weights, policy and tail convention across both
   controls. Record all outcomes and time the first newly requested object, excluding
   pre-existing scene geometry.

Use geometric/semantic gates for object class, count, one-per-planter placement, support,
unchanged initial objects, no extras and commit state. Avoid exact object IDs and arbitrary
unspoken heights. Keep botanical fidelity and appearance-before-speech-end as separate
criteria. These are new manual development criteria, not a claim of blind evaluation.

Durable local artifacts:

- [Selection and category keys](../data/runs/causal-tree-selection-20261110.json).
- [124-case CTC manifest](../data/runs/causal-tree-ctc-20261110.json), including explicit policy.
- [Training console](../data/runs/causal-tree-training-20261110-a1-console.log).
- `adapters/audio-build-causal-tree-20261110-a1/config.json`: selected step,
  baseline, evaluation history, source keys and restored selected-checkpoint metrics.
- `adapters/audio-build-causal-tree-20261110-a1/dev-predictions-step-*.json` and
  `dev-predictions-selected.json`, especially key `6c0f7fedfc47e4c5`.

The completed training invocation was:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python audio-bridge/c5_build.py \
  --resume-adapter adapters/audio-build-ctc720-20261110-a1 \
  --causal-boundaries-json data/runs/causal-tree-ctc-20261110.json \
  --out adapters/audio-build-causal-tree-20261110-a1 \
  --steps 100 --batch 4 --lr 1e-5 --eval-every 25 --no-wandb
```

Do not launch that command over an existing run. A fresh experiment requires a new empty
output directory. Inspect the selected checkpoint and per-case DEV outputs before a new
take, then start the selected adapter:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python audio-bridge/live_server_audio.py \
  --adapter adapters/audio-build-causal-tree-20261110-a1
```

Connect/reset the viewer to the actual source `scene_before`. The palm-tree DEV case needs
its deck and purple planters; an empty initial scene is inappropriate for that request.
Replay real audio progressively, using the matching policy and tail convention:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  encoder-test/.venv/bin/python audio-bridge/live_mic.py \
  data/audio/eleven_v3/6c0f7fedfc47e4c5.wav \
  --boundary-policy adapters/audio-build-causal-tree-20261110-a1/boundary_policy.json \
  --flush-audio-tail --trace-jsonl data/runs/live/causal-tree-dev-TAKE-client.jsonl
```

Keep the matching-session server trace, actual UI capture and final viewer state. Check
complete requested geometry, relations, repeated objects and commit state separately from
syntax or renderer acknowledgements. Use `summarize_live.py --client ... --server ...
--audio-duration ... --speech-end ... --out ...` with measured WAV duration and a clearly
identified offline speech-end reference; trailing silence does not establish pre-speech-end
success. If no complete scenario passes, preserve all failures and report the selected
checkpoint, remaining coverage gaps and next experiment without claiming a fix.
