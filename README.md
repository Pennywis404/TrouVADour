# VoxScene

**Describe a scene. Watch it take shape while you're still speaking.**

I'm building VoxScene to explore that idea. I want to say something like “a yellow
house, a tree on the right… actually, mirror it to the left” and see the scene evolve
as I speak. Hesitations and corrections are part of the interaction.
The current experiment uses English speech.

The full local pipeline runs. Getting it to build the right scene consistently is
still the hard part. This is a research prototype, and I'm keeping the results visible.

![VoxScene placing three trees on the three starting planters](docs/media/voxscene-palms-complete.jpg)

*One complete recorded validation scenario: the starting scene contains three planters;
the model adds a stylized tree to each and commits them. This run finishes after the
utterance ends. It is a constrained demo, not a live-human or general-reliability result.*

[Watch the complete recorded-audio run](docs/media/voxscene-palms-complete.mp4) ·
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

The first three fixed recorded-audio requests all failed to produce their complete
scenes. A focused follow-up now completes the three-planter scenario above. The
house-and-trees request still fails, and a new test changing both the voice and wording
also fails. **I don't yet have reliable live-human or during-speech scene completion.**

For that recovery experiment, I delayed training targets until their reference audio
cut was available, increased tree-example sampling, added a tree validation case and
delivered the final audio frames that were previously left unused. The
[tree-recovery notes](docs/TREE_RECOVERY_2026-11-10.md) contain the successful take and
the failures. Earlier [verification notes](docs/ALIGNMENT_VERIFICATION_2026-11-10.md)
preserve the original three-case results and adaptation metrics.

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

With those artifacts available, these commands use the constrained tree-recovery adapter.
Start the server from the repository root:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python audio-bridge/live_server_audio.py \
  --adapter adapters/audio-build-causal-tree-20261110-a1
```

Open [the model studio](http://127.0.0.1:8765/viewer/) and click **connect model**.
In another terminal, start the microphone client:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 \
  encoder-test/.venv/bin/python audio-bridge/live_mic.py \
  --boundary-policy adapters/audio-build-causal-tree-20261110-a1/boundary_policy.json \
  --flush-audio-tail
```

Pass a WAV path after `live_mic.py` to replay recorded audio progressively. Stop the client
before resetting the scene. The [recording checklist](docs/TONIGHT_DEMO.md) covers traces
and the fixed test inputs.

For the recorded planter demo, choose **Examples → Opus v0.3.1 (training data) · valid →
example 126**, connect the model, and select **This example's scene**. Use
`data/audio/eleven_v3/6c0f7fedfc47e4c5.wav` as the client's audio path. The initial deck
and planters are supplied context; the three new trees come from model predictions.

## Notes and credits

VoxScene was previously called **TrouVADour**; older reports and recordings use that name.
The repository directory is still `voice-cad`.

The two bundled tree skins come from [Kenney's Nature Kit](https://kenney.nl/assets/nature-kit),
with the original [CC0 license](viewer/environment-assets/kenney/License.txt). The audio stack
builds on [NVIDIA's FastConformer](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi)
and the [MLX-community Qwen3-4B Instruct checkpoint](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit).

The [synthetic-data review](docs/SYNTHETIC_DATA_AUDIT_2026-11-10.md) documents the teacher-generated
instructions, ElevenLabs speech and limitations of the current splits.
