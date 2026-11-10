# VoxScene

**Describe a scene. Watch it take shape while you're still speaking.**

I'm building VoxScene to explore that idea. I want to say something like “a yellow
house, a tree on the right… actually, mirror it to the left” and see the scene evolve
as I speak. Hesitations and corrections are part of the interaction.
The current experiment uses English speech.

The full local pipeline runs. Getting it to build the right scene consistently is
still the hard part. This is a research prototype, and I'm keeping the results visible.

![A real VoxScene audio-model run](docs/media/voxscene-live.jpg)

*Recorded speech streamed through the actual model. The yellow house appears during
the audio; the two requested trees are missing. This is a partial result.*

[Watch that recorded-audio run](docs/media/voxscene-recorded-demo.mp4) ·
[Explore the UI in Figma](https://www.figma.com/design/nzUPxxgGYUeKG6F1ufNLff?node-id=4-139)

## What I've built

Audio arrives progressively, the model predicts small scene edits, and Three.js
renders them. Objects can appear as tentative geometry, change as the request develops,
and become solid when committed.

The studio shows the input source, last model-step time, scene objects, accepted edits,
warnings and rejected edits in the top-right corner. These are session measurements;
they don't estimate whether the model understood the request.

I also keep traces linking the audio, model outputs and completed renderer calls,
so I can check when something appeared and where a failure started.

## Where it is today

The latest three recorded-audio checks produced a house without its garage, a house
without its trees, and a window panel instead of benches. **None of the three final
scenes fully matched the request.** Live-human microphone quality is still unverified.

The latest adaptation used 720 training examples and improved exact edit-operation
F1 from **8.6% to 13.2%** on 13 fixed validation examples. That's a small diagnostic,
not scene accuracy or a general benchmark. The [verification notes](docs/ALIGNMENT_VERIFICATION_2026-11-10.md)
include the failed takes, timings and training details.

My next priority is better supervision: consistent audio boundaries, correct scene labels,
more varied instructions and a separate real-voice evaluation. The
[evaluation plan](docs/STREAMING_EVALUATION.md) separates scene correctness from speed
and exact command matching.

## How it works

The ML idea I'm exploring is **incremental audio-to-scene generation**. As speech
arrives, the model decides whether to wait, add something, update an existing object
or commit a change. The goal is to make useful decisions before the sentence is finished.

```text
Microphone or progressively replayed WAV
  → frozen FastConformer encoder
  → trained audio projector
  → Qwen3-4B + LoRA
  → incremental scene edits
  → Three.js
```

I keep the speech encoder and the base language-model weights frozen. A small learned
MLP projector maps speech features into the language model's embedding space, and LoRA
adapters learn the scene-editing behavior. I train the projector and adapters together
with supervised examples pairing synthetic speech with incremental scene edits.

The decoder receives acoustic embeddings, the starting scene and its previous responses.
The encoder's CTC head (Connectionist Temporal Classification) supplies estimated word
boundaries and readable trace labels. Those boundaries determine which new audio frames
reach the decoder at each step.

The model predicts a [small scene language](data-gen/spec_v0.3.md) with primitives, houses,
trees and spatial relations. Three.js turns those commands into geometry.

## Try it locally

To view saved examples without model weights:

```bash
python3 -m http.server 8766 --bind 127.0.0.1
```

Open [the studio](http://127.0.0.1:8766/viewer/) and choose **Examples**. Saved predictions
and reference scenes are labelled separately. Three.js loads from a CDN.

For audio inference, the current setup uses an Apple Silicon Mac, Python 3.12+, `uv`
and `ffmpeg`. FastConformer runs on PyTorch/MPS; the decoder runs on MLX.

```bash
uv sync
uv sync --project encoder-test
```

You'll also need the FastConformer and Qwen base weights, plus the trained LoRA and
projector. **The trained weights and test WAVs are local artifacts; a fresh clone doesn't
include them.** The tracked adapter directories contain experiment metadata.

With those artifacts available, these commands reproduce the latest 720-example experiment.
Start the server from the repository root:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python audio-bridge/live_server_audio.py \
  --adapter adapters/audio-build-ctc720-20261110-a1
```

Open [the model studio](http://127.0.0.1:8765/viewer/) and click **connect model**.
In another terminal, start the microphone client:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 \
  encoder-test/.venv/bin/python audio-bridge/live_mic.py \
  --boundary-policy adapters/audio-build-ctc720-20261110-a1/boundary_policy.json
```

Pass a WAV path after `live_mic.py` to replay recorded audio progressively. Stop the client
before resetting the scene. The [recording checklist](docs/TONIGHT_DEMO.md) covers traces
and the fixed test inputs.

## Notes and credits

VoxScene was previously called **TrouVADour**; older reports and recordings use that name.
The repository directory is still `voice-cad`.

The two bundled tree skins come from [Kenney's Nature Kit](https://kenney.nl/assets/nature-kit),
with the original [CC0 license](viewer/environment-assets/kenney/License.txt). The audio stack
builds on [NVIDIA's FastConformer](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi)
and the [MLX-community Qwen3-4B Instruct checkpoint](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit).

The [synthetic-data review](docs/SYNTHETIC_DATA_AUDIT_2026-11-10.md) documents the teacher-generated
instructions, ElevenLabs speech and limitations of the current splits.
