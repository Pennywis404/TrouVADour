# TrouVADour recording checklist

## Acceptance

The demo is continuous audio into FastConformer, acoustic frames into the projector and
Qwen/LoRA decoder, and incremental predicted edits applied to Three.js. CTC supplies estimated
word boundaries and readable trace labels; its text is not the decoder input.

A successful streaming take needs a valid model edit **and** a viewer application before the
utterance physically ends. A good final scene alone is insufficient. Inspect the visible scene
and recording as well: a renderer acknowledgement is not proof of semantic correctness.

## Start a take

Run one local model workload at a time. Commands below use existing environments and cached
weights; they were prepared while waiting for the GPU window. They do not establish a fresh
end-to-end result by themselves.

1. From the repository root, start the decoder:

   ```bash
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python audio-bridge/live_server_audio.py
   ```

2. Open `http://127.0.0.1:8765/viewer/` and click **connect model**. Choose an empty scene for
   the three recorded tests below. This resets the decoder and opens a new server JSONL trace.

3. Start the streaming client, from the repository root:

   ```bash
   PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
     encoder-test/.venv/bin/python audio-bridge/live_mic.py \
     --trace-jsonl data/runs/live/client-microphone-TAKE.jsonl
   ```

4. Speak in English. End the take with Ctrl+C, which flushes the remaining encoder tail.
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
  data/audio/eleven_v3/KEY.wav --trace-jsonl data/runs/live/client-TAKE.jsonl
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

Use the actual WAV duration, not the final CTC timestamp. The summary compares wall time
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
