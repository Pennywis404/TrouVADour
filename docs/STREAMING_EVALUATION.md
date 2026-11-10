# Evaluating streaming speech to 3D

## Current measurements

The [streaming report](STREAMING_VERIFICATION_2026-11-10.md) and
[alignment report](ALIGNMENT_VERIFICATION_2026-11-10.md) document three fixed recorded-audio
cases. Client/server traces measure model requests, waits, edits, errors and after-render
viewer acknowledgements. Screenshots and decoded commands support a **manual complete-request
assessment**. These are development diagnostics, not an independent benchmark or a measured
live-human success rate. A renderer acknowledgement establishes execution, not correctness.

The adaptation trainer selects checkpoints by exact edit-operation F1 at each word step,
with validation loss breaking ties. This score is sensitive to object IDs, command spelling
and timing. It is **not semantic scene F1**. Low loss or improved boundary MAE alone does
not establish better scenes.

An existing [static scorer](../data-gen/score_scene.mjs) already replays edits and matches
objects without IDs: equal brick and literal color, bounding-box IoU ≥ 0.5, and greedy
one-to-one matching. It discounts unchanged initial objects and drops edits that crash
replay. Its boxes ignore rotation; it does not assess all attributes, actual mesh shape,
commit state, correction timing or human intent. It is a partial geometry proxy, not the
complete-request judge. The proposed extensions below are not yet implemented.

## Proposed scene and temporal scorecard

1. **Executed scene correctness.** Compare interpreter states rather than DSL strings.
   Match objects independently of IDs using type and geometry in the fixed world coordinate
   frame. Report object precision, recall, F1, extra/missing counts and complete-request
   success. Evaluate specified color, dimensions and other attributes separately; do not
   penalize unspecified dimensions. Declare matching tolerances before evaluation. Minecraft
   action evaluation provides a related precedent: micro-F1 over net executed action tuples,
   including action, color and coordinates, rather than generated code text
   ([Kranti, Hakimov and Schlangen, 2024](https://aclanthology.org/2024.findings-emnlp.652/)).

2. **Spatial relations and corrections.** Check left/right, behind/in-front, above/below,
   counts and mirror relationships against matched objects. Annotate expected intermediate
   states around corrections such as “three meters—no, two.” Report whether the intended
   object changes, whether the correction succeeds, and whether unrelated objects survive.
   Check reference labels manually first: an overlapping mirrored-bench target is unsuitable
   as an unquestioned success criterion.

3. **Time to correct geometry.** Measure the first correctly rendered predicted object and
   first stable-correct state relative to the relevant spoken semantic cue, using wall time
   and after-render evidence. Report first-correct-before-speech-end success, correction lag
   and complete-request success together. Independently annotate speech end and cue times
   for evaluation: **the WAV’s trailing one-second silence earns no extra streaming credit**.
   Reference timestamps never enter the live client or decoder. Keep failures and missing
   geometry in the denominator; do not report latency only for successes without its success
   rate. With three cases, show individual times rather than persuasive-looking percentiles.

4. **Temporal stability.** Measure unnecessary revisions, time from first-correct to
   stable-correct state, and false-object visibility duration. Requested corrections are
   legitimate state changes, not churn. This adapts the distinction between correctness,
   first-correct response, first-final response and edit overhead from incremental ASR
   ([Baumann, Atterer and Schlangen, 2009](https://aclanthology.org/N09-1043/)); it is a
   proposed scene-level adaptation, not an established TrouVADour benchmark.

Hold out whole source-dialogue families, keeping their paraphrases and TTS renditions
together. Add separate unseen-voice and independently recorded human-speech checks.
Report per-family results and, with sufficient families, uncertainty clustered by family.
Freeze validation rules and final test cases before selecting checkpoints.

## Tools and a possible later RL reward

[CLEVR-Math on Hugging Face](https://huggingface.co/datasets/dali-does/clevr-math) has
image/question/numeric-answer examples and a held-out multihop configuration. It can inspire
compositional tests; it supplies neither streaming audio nor target scene trajectories.

[IGLU Gridworld](https://arxiv.org/abs/2206.00142) is a lightweight 3D RL environment
(Zholus et al., 2022, preprint). Its reward maximizes block intersection over translations
and rotations. That invariance is inappropriate here: it could forgive wrong positions
or left/right relationships.

A future reward could combine verified prefix/final scene correctness with penalties for
invalid edits and false-object duration. Reward latency only when the corresponding output
is correct. Keep target states inside the training/evaluation scorer, never the live input.
Implement and validate this scorer before spending on RL.
