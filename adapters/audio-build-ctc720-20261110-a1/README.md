# Experimental CTC-boundary adaptation: 720 TRAIN

This directory contains the selected **step-100** checkpoint from a 200-step local MLX
warm-start of `adapters/audio-build`. Training completed in **9.9 minutes**, using 720
original TRAIN examples and the same 13 DEV examples as the preceding 100-example run.
Batch size is 4, learning rate `1e-5`, seed 0, with evaluation every 50 steps. Selection
uses fixed-DEV edit-operation F1, with DEV loss breaking ties; the selected weights are
restored before `config.json` is written. No TEST examples enter adaptation or selection.

Use this LoRA and projector together with the accompanying `boundary_policy.json`.
That policy is copied byte for byte from the original 100-TRAIN/13-DEV calibration and
is not refitted on the 720-example subset. It applies a constant −0.400 s correction
to CTC endpoints, with the shared runtime projector-grid and monotonic boundary rules.

Policy SHA-256: `f231f643021e6464afa3b267b8148822e67c3c7c119475fef4cad33765abb467`.

DEV operation F1 changes from 0.085714 to 0.131579: correct operations rise from 3/43
to 5/43, precision changes from 3/27 to 5/33, and exact examples remain 0/13. Selected
DEV loss is 0.329298 versus baseline 0.323697. `config.json` records source keys, the
baseline, evaluation history and restored selected checkpoint.

The three real progressive-WAV a4 diagnostics still achieve **0/3 complete requested
scenes**: one house without a garage, one yellow house without its trees, and a yellow
window/panel instead of corrected benches. Geometry appears before the supplied reference
speech end in two cases; the house/garage case first renders at 5.278825 s after its
5.200 s reference speech endpoint. TTS endpoints are approximate offline timing references.

This is an experimental coupled checkpoint/policy, retained for comparison. It is not
the default adapter and does not replace the original weights. Evidence, hashes and actual
viewer states are recorded in `data/runs/live/acceptance-20261110-a4-manifest.json` and
`docs/ALIGNMENT_VERIFICATION_2026-11-10.md`. The repeated recordings and narrow DEV subset
do not establish unseen-test, speaker-independent or live-human reliability.
