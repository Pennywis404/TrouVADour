# Real-model streaming verification — 10 November 2026

## Result

The acoustic pipeline built visible Three.js geometry **before the audio ended on all three
preselected recorded-English inputs**. None of the three final scenes fully matched its
requested scene. This verifies streaming execution and rendering, while exposing a remaining
quality problem upstream of the renderer.

These were existing ElevenLabs WAVs replayed progressively at their original pace. No new
speech was generated. This is a recorded-audio test, not a live-human microphone result.

| Test | Audio duration | First model edit | First rendered geometry | Final scene |
|---|---:|---:|---:|---|
| 28 — house + garage | 6.200 s | 1.485 s | **1.580 s** | Two overlapping houses; garage missing |
| 31 — yellow house + two trees | 7.320 s | 2.130 s | **2.134 s** | Correct house and one left tree; right tree missing |
| 40 — corrected yellow benches | 7.480 s | 0.990 s | **0.992 s** | Window and white boards; requested benches missing |

All initial scenes were empty. There were 49 model requests/results, 41 waits, eight nonempty
results and ten operations, including three commits. No model errors, committed-CTC revisions,
rejected edits, interpreter warnings or browser console errors were observed in these takes.
These counts include non-geometric commit operations; they are not ten independently correct
objects or instructions.

## Evidence chain

- The client receives the WAV progressively through ffmpeg and runs the actual frozen
  FastConformer on MPS. The decoder is the local Qwen3-4B 4-bit base, trained projector and
  existing LoRA adapter. No weights were changed.
- CTC supplies boundaries and trace labels. The decoder consumes projected acoustic frames,
  the initial scene and prior responses; the recognized words are not its text input.
- Model time is measured relative to the client's `source.start` using monotonic elapsed time.
  The audio deadline is the WAV's actual frame-count/sample-rate duration.
- Viewer evidence is now queued until **after `renderer.render()`** in the Three.js animation
  loop. The matching-session trace contains wall time, frame number, draw calls, positive
  visible-object count and the scene object snapshot.
- The first rendered frames above have positive object counts and draw calls, and occur before
  their audio deadlines. `captured_s` alone was not used to establish streaming timing.
- Saved screenshots confirm the visible final scenes. Independent CPU replay of the generated
  edit lines exactly matches every final viewer snapshot.

The render trace records the renderer call completing; it does not measure display scan-out.
Final screenshots do not independently timestamp the earlier first frame. The combined trace
supports the stated execution/rendering claim, while semantic correctness is checked separately.

## Controlled diagnosis: boundaries, not a rendering substitution

On the previously inspected test-31 diagnostic, the current decoder was run three times on
**identical cached acoustic vectors**:

| Condition | Result |
|---|---|
| Training's TTS boundaries, KV cache on | Exact expected edits: house, right tree, mirrored left tree and commit |
| Same TTS boundaries, KV cache off | Same exact expected edits |
| Recorded live CTC boundaries, KV cache on | Exact reproduction of the live failure: house and left tree only |

Changing only the partitions is sufficient to reproduce this case's failure. The gold-boundary
comparison also gives no evidence of a KV-cache defect on this case. It does not prove that
all model weights are adequate, or that live and cached feature values are numerically identical.

For test 31, all twenty segment endpoints differ from the training endpoints; the mean absolute
difference is approximately 336 ms. All twenty recognized words agree. This is stronger evidence
of a training/runtime segmentation mismatch than a claim that Three.js cannot draw these objects.
The renderer is faithfully executing the wrong edit stream in these takes.

The diagnostic is offline and uses gold alignment only as a control. Gold timestamps were
**never injected into the live client or used to obtain the reported streaming timings**.

The representation and generated labels also have limits: the bench reference uses boxes,
and its mirror operation places both reference benches at the same origin. A richer renderer
and better labels remain useful work; they do not explain away the measured upstream errors.

## Artifacts and reproduction

Local, git-ignored evidence is under `data/runs/live/`:

- `accept-20261110-ex28-a1-client.jsonl`, matching server session `3597d62b99cb`.
- `accept-20261110-ex31-a1-client.jsonl`, matching server session `d48e9874806c`.
- `accept-20261110-ex40-a1-client.jsonl`, matching server session `c55dfad1b077`.
- Per-take `*-summary.json`, `*-console.log` and `*-view.jpg` files.
- `diagnostic-20261110-ex31-boundaries.json` and its console log.
- `acceptance-20261110-manifest.json`: artifact paths, durations and weight/input hashes.

Use the [recording checklist](TONIGHT_DEMO.md) to reproduce the progressive audio path. The
controlled comparison is reproducible with:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python \
  audio-bridge/diagnose_cached_stream.py --key 5872c713c3dfda72 \
  --client-trace data/runs/live/accept-20261110-ex31-a1-client.jsonl \
  --out data/runs/live/diagnostic-ex31-reproduction.json
```

These are three development diagnostics, including a previously inspected case, each run once
through the live path. They are not an unseen benchmark or a reliability estimate. No training,
paid remote job, publication or push was performed.

## Next quality fix

Make the training/evaluation segmentation consistent with the intended online frontend, or
calibrate a boundary policy using training/development material. Keep a separate, independently
written human-speech check. Do not hard-code a shift selected from these three test outputs and
present the resulting improvement as unseen-test performance.
