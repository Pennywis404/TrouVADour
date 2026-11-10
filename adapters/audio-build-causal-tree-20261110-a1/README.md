# Experimental causal tree adapter

This directory contains the restored **step-75 checkpoint from 100 local MLX updates**,
completed in **7.7 minutes**. It warm-starts
`adapters/audio-build-ctc720-20261110-a1`, retaining the same frozen speech encoder and
training only the audio projector and Qwen LoRA. Batch size is 4, learning rate `1e-5`,
seed 0, with evaluation every 25 updates.

The adaptation subset has **110 unique original TRAIN examples**: ten clean tree examples
and 100 general examples. Repeating each tree case ten times gives **200 weighted training
rows**. All **14 original VALID examples**, including the sole held-out tree case, are
evaluated at every checkpoint. The source manifest is
`data/runs/causal-tree-ctc-20261110.json`; selection/category keys are in
`data/runs/causal-tree-selection-20261110.json`.

Trusted scene edits are retimed to the earliest observed acoustic cut that reaches their
original reference endpoint. All actions are preserved. A bounded final audio tail is
part of this training format. Use this LoRA and projector together with this directory's
`boundary_policy.json` and the experimental `live_mic.py --flush-audio-tail` option, which
sends actual remaining audio once at EOF or capture stop, bounded to 32 encoder frames.
The policy is copied unchanged from the prior calibration: constant −0.400 s correction,
SHA-256 `f231f643021e6464afa3b267b8148822e67c3c7c119475fef4cad33765abb467`.
No reference timestamps enter runtime decoding.

Selection prioritizes untimed tree-case operation F1, with general timed F1 required to
remain at least its own baseline. At selected step 75:

| DEV metric | Baseline → selected |
|---|---:|
| Tree-case operation F1 | 0 → 0.666667 |
| Global timed operation F1 | 0.024390 → 0.102041 |
| General timed operation F1 | 0.026316 → 0.086957 |
| Strict exact word-by-word examples | 0/14 → 0/14 |
| Loss | 0.252950 → 0.262812 |

`config.json` records selection and history. `dev-predictions-step-*.json` and
`dev-predictions-selected.json` retain every case's predictions and acoustic cuts.
Retiming changes the evaluation condition, so these timed scores should be compared
within this run rather than directly against earlier boundary formats.

One real progressive-WAV development take passes a bounded geometric check: three
committed trees align with the three supplied purple planters, with no extra objects or
changes to the initial scene. Model tree/commit results arrive at 5.759756/6.139455 s;
the first new-tree/all-solid render snapshots occur at 5.771168/6.131168 s. All follow
the 5.400 s WAV end and 4.400 s approximate speech endpoint. **This is not a during-speech
success.** Tree height was not spoken; the prediction differs from the teacher's arbitrary
height, and botanical palm shape is not modeled by the round-tree renderer.

Two other real takes fail: the house-and-two-trees request produces three coincident
houses, and a new extended request in macOS Daniel's voice produces one purple sphere.
The latter changes both wording and voice, so it does not isolate a voice effect.

The new TRAIN subset excludes all original TEST/VALID source families, but inherited
weights already saw legacy source-family overlap. The tree DEV case also participates
in checkpoint selection. These are development results, not an unseen-family benchmark
or established human-speech reliability. Original/default weights remain unchanged;
these experimental weights and detailed run artifacts are local.

See `docs/TREE_RECOVERY_2026-11-10.md`, its recorded video, and
`data/runs/live/tree-recovery-20261110-manifest.json` for actual matching-session viewer
states, timing definitions and artifact hashes.
