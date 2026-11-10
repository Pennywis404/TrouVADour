# Boundary-adaptation diagnostic — 10 November 2026

Experimental warm-start of `adapters/audio-build`, **not the default adapter**.
The original LoRA and projector are unchanged. Weight files remain local and
git-ignored; this directory versions only the run metadata and timing policy.

- 100 TRAIN examples; the same 13 VALID examples at every checkpoint.
- 200 updates, batch 4, learning rate `1e-5`, seed 0.
- Both LoRA and projector resumed from the original checkpoint.
- Fixed timing policy fitted on TRAIN and selected on VALID, without TEST data.
- Best checkpoint: step 50, selected by word-step exact edit-operation F1, then loss.
- DEV F1: 0.0857 → 0.0896; correct edit hits remain 3 of 43; exact sequences 0/13.
- Final step 200 is worse and was discarded; saved weights were restored from step 50.
- Three progressive recorded-audio checks remain 0/3 for complete requested scenes.

This is evidence that a short, small-subset adaptation is insufficient, not a
successful release. See [verification](../../docs/ALIGNMENT_VERIFICATION_2026-11-10.md)
and the distinction between [DSL and semantic metrics](../../docs/STREAMING_EVALUATION.md).

To reproduce this diagnostic with its existing local weights, start the audio
server with `--adapter adapters/audio-build-ctc-20261110-a1` and run the client
with `--boundary-policy adapters/audio-build-ctc-20261110-a1/boundary_policy.json`.
The matching timing policy is required for this comparison. It is not a set of
reference timestamps and never supplies transcript text to the acoustic decoder.
