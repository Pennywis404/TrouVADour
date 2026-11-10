# VoxScene recording checklist

## Current recorded demo

The [complete planter take](media/voxscene-palms-complete.mp4) adds three stylized trees
to three supplied planters. It completes **after speech and WAV end**; it does not pass
the during-speech acceptance criterion below. The house-and-trees take and a new take
changing voice and wording both fail. See the [recovery report](TREE_RECOVERY_2026-11-10.md)
for the selected checkpoint, timings, provenance and morning controls.

To reproduce the bounded planter scenario, choose **Examples → Opus v0.3.1 (training
data) · valid → example 126**, connect the model, then select **This example's scene**.
The deck and three purple planters are initial context. Replay
`data/audio/eleven_v3/6c0f7fedfc47e4c5.wav` with the client below; only the three trees
are requested new geometry. Do not start this request from an empty scene.

## Acceptance

The demo is continuous audio into FastConformer, acoustic frames into the projector and
Qwen/LoRA decoder, and incremental predicted edits applied to Three.js. CTC supplies estimated
word boundaries and readable trace labels; its text is not the decoder input.

A successful streaming take needs a valid model edit **and** a viewer application before the
utterance physically ends. A good final scene alone is insufficient. Inspect the visible scene
and recording as well: a renderer acknowledgement is not proof of semantic correctness.

## Start a take

Run one local model workload at a time. Commands below use existing environments and cached
weights. Commands alone do not establish a fresh end-to-end result.

1. From the repository root, start the decoder:

   ```bash
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python audio-bridge/live_server_audio.py \
     --adapter adapters/audio-build-causal-tree-20261110-a1
   ```

2. Open `http://127.0.0.1:8765/viewer/` and click **connect model**. Choose an empty scene for
   the three recorded tests below. This resets the decoder and opens a new server JSONL trace.

3. Start the streaming client, from the repository root:

   ```bash
   PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
     encoder-test/.venv/bin/python audio-bridge/live_mic.py \
     --boundary-policy adapters/audio-build-causal-tree-20261110-a1/boundary_policy.json \
     --flush-audio-tail \
     --trace-jsonl data/runs/live/client-microphone-TAKE.jsonl
   ```

4. Speak in English. End the take with Ctrl+C. The opt-in flag sends one bounded remaining
   audio segment at capture stop or WAV EOF; it does not flush on conversational pauses.
   Stop the client before resetting/reconnecting the viewer. A stale session or a revision
   to an already emitted CTC prefix fails visibly and requires a fresh take.

The viewer hides browser speech recognition and text-input controls in audio mode. Use the
audio client, not the older browser microphone button intended for the separate text model.

## Fixed recorded-audio diagnostic

These three existing test examples were selected before the new runtime was exercised:

| Example | Audio key | Task |
|---|---|---|
| 28 | `123c462917341dd9` | House and a garage behind it |
| 31 | `5872c713c3dfda72` | Yellow house, tree and mirrored tree; previously inspected diagnostic |
| 40 | `539883b43f3d65e5` | Yellow bench, length correction and mirror |

For each key, reset/connect the empty viewer scene and replace `KEY` and `TAKE` below:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  encoder-test/.venv/bin/python audio-bridge/live_mic.py \
  data/audio/eleven_v3/KEY.wav \
  --boundary-policy adapters/audio-build-causal-tree-20261110-a1/boundary_policy.json \
  --flush-audio-tail --trace-jsonl data/runs/live/client-TAKE.jsonl
```

WAV replay is progressive and uses runtime CTC boundaries, not gold TTS alignment. Label the
video **recorded audio streamed through the model**. Preserve all three outcomes; they are
development diagnostics, not a fresh blind benchmark. Live microphone takes are labelled
separately and test a different speech distribution.

## Evidence per take

Keep the client trace, corresponding server trace and screen recording together. Generated
traces live under the git-ignored `data/runs/`; raw microphone audio is not stored by this
client. Use the recording software's microphone track when recording a narrated live take.

```bash
python3 audio-bridge/summarize_live.py \
  --client data/runs/live/client-TAKE.jsonl \
  --server data/runs/live/SERVER-TAKE.jsonl \
  --audio-duration ACTUAL_WAV_DURATION_SECONDS \
  --out data/runs/live/summary-TAKE.json
```

Use the actual WAV duration, not the final CTC timestamp. Add `--speech-end SECONDS` when
an independently measured speech endpoint or approximate TTS reference is available;
label that reference. Exclude supplied initial objects when timing newly requested geometry.
The summary compares wall time
since capture began: `captured_s` alone can conceal an input backlog. For a microphone take
with no measured end time, omit `--audio-duration`; pre-end timing remains unverified.

Optional `--wandb-offline` stores numeric aggregate metrics locally. It does not sync traces
or conversation text to W&B. Model results, waits, rejected edits, rendering warnings and
missing evidence stay in the report; rejected output is not replaced by a hand-authored edit.

## Small live check to review before recording

These are new draft prompts, independent of the generated test examples. Review the target
changes before using them; do not describe them as human-validated benchmark labels yet.

| Initial scene | Spoken request | Target to check manually |
|---|---|---|
| Empty | Make a red cube. Now make it blue. | One box; final color blue; first geometry appears while the correction is still being spoken. |
| Empty | Add a house, then put a tree to its right. | One house and one tree; tree is to the house's right. |
| Empty | Make two green spheres, side by side. | Two green spheres; no unintended extra object. |
| One blue box | Move the blue box one meter left. | Same object, displaced one meter on x. |
| Empty | Wait, I am still deciding. | No geometry created. |

Default dimensions and internal object IDs are not exact-match targets when the speaker did
not specify them. Record failures and latency. Passing a small rehearsed demo does not
establish broad voice-to-3D quality; see the [data review](SYNTHETIC_DATA_AUDIT_2026-11-10.md).
