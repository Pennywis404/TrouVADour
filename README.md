# TrouVADour

An experimental English speech-to-3D system: listen to incoming audio, predict small scene
edits, and display tentative objects, corrections and commits in Three.js. The research goal
is to build a useful scene **while the speaker is still talking**.

The acoustic pipeline and local training artifacts exist. **Real-model checks on 10 November
2026 confirmed geometry appeared before audio ended on three recorded-English inputs**;
none of their final scenes fully matched the request. A controlled diagnostic identified a
training/live boundary mismatch on one case. Follow-up calibration and a small supervised
adaptation have not fixed those scenes. See the [baseline verification](docs/STREAMING_VERIFICATION_2026-11-10.md)
and [alignment/adaptation results](docs/ALIGNMENT_VERIFICATION_2026-11-10.md).
The output is a constrained scene language rendered as meshes; the earlier CadQuery/STL
experiments are historical prototypes. Live-human microphone quality remains unverified.

## How it works

```text
Microphone / progressively replayed WAV, mono 16 kHz
  → frozen FastConformer encoder (PyTorch/MPS, 480 ms lookahead)
  → 512-dimensional acoustic frames, every 80 ms
  → trained MLP projector, stacking two frames per vector
  → Qwen3-4B Instruct, 4-bit MLX base + trained LoRA
  → incremental scene edits / <wait> / revise / commit
  → scene interpreter → Three.js viewer
```

FastConformer's CTC head estimates word boundaries and supplies readable debugging labels.
**Transcript text is not passed into the acoustic decoder.** At each boundary, the decoder
receives the new projected audio, the initial scene and its previous responses. CTC timing
still influences segmentation; it is not a verified acoustic word-end annotation.

The [edit language](data-gen/spec_v0.3.md) describes primitives, houses, trees, groups,
repeats and spatial relationships. For example:

```text
+ house1: house color=yellow
revise house1.color=blue
commit house1
```

The viewer renders tentative geometry transparently, highlights revisions and makes committed
objects solid. Live predictions are replayed on a candidate scene; crashing, cyclic or
unparseable edits are rejected and recorded without replacing them with authored geometry.
Atmospheric lighting and two bundled [Kenney Nature Kit](https://kenney.nl/assets/nature-kit)
tree skins improve presentation. Their original [CC0 license](viewer/environment-assets/kenney/License.txt)
is included; the large experimental asset collection is not needed. These skins apply only
to requested tree objects and do not supply missing model predictions.

## Three ways to inspect it

| Mode | What happens | What it establishes |
|---|---|---|
| Saved examples | The viewer plays stored gold edits or stored predictions. | Inspectable outputs; no model inference. |
| Recorded audio through the model | A WAV is read progressively through the encoder and decoder, using runtime CTC boundaries. | A repeatable acoustic streaming diagnostic. |
| Live microphone | Newly captured speech follows the same acoustic path. | A separate test of real speech, timing and robustness. |

The audio server hides the browser text/speech-recognition controls, which belong to a
separate text-model experiment. Label recordings by the mode actually used.

## Run locally

The current runtime targets an Apple Silicon Mac, with Python 3.12+, `uv`, `ffmpeg`, and a
WebGL-capable browser. NeMo explicitly uses MPS; the decoder uses MLX. Linux/GPU portability
has not been verified for this checkout.

For saved-example playback, serve the repository root:

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Open <http://127.0.0.1:8765/viewer/>. Three.js is loaded from a CDN, so this viewer needs
network access unless those browser resources are already cached. This server runs no model.

For the model path, create the two environments from their checked-in dependency files:

```bash
uv sync
uv sync --project encoder-test
```

**A fresh clone does not contain everything needed for inference.** It also needs the cached
FastConformer and `mlx-community/Qwen3-4B-Instruct-2507-4bit` base weights, plus the local
`adapters/audio-build/adapters.safetensors` and `projector.safetensors`. These trained weights
are git-ignored; no published adapter download is provided here. Recorded diagnostics also
require the ignored WAV files under `data/audio/eleven_v3/`. Dependency installation does
not restore these artifacts.

With those existing artifacts available, start the decoder from the repository root:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python audio-bridge/live_server_audio.py
```

Open the viewer, click **connect model**, then start the microphone client in another terminal:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  encoder-test/.venv/bin/python audio-bridge/live_mic.py
```

Stop the client before resetting the scene. The [recording checklist](docs/TONIGHT_DEMO.md)
contains progressive WAV commands, fixed diagnostic inputs and acceptance criteria. A
successful streaming take needs a valid edit and viewer application before speech ends,
followed by a visual check of the actual scene.

## Evidence and limitations

The latest runtime fixes address acoustic segment slicing, NeMo timestamp indexing, EOF
flushing, stale sessions and unsafe scene predictions. CPU checks report **57 Python tests
with one optional NeMo test skipped**, plus **5 passing JavaScript tests**. The installed
NeMo boundary suite separately passed all nine tests using synthetic CPU logits, without
loading an ASR model. These checks establish bookkeeping and failure handling, not voice
recognition or scene quality. The separate real-model run in the verification report establishes
the three recorded-audio streaming outcomes and their quality limits.

The historical [audio runbook](audio-bridge/RUNBOOK.md) records roughly 22% final-scene F1;
it is not a result for the repaired live path. The [journal](docs/JOURNAL.md) preserves earlier
experiments, estimates and proposals.

Training uses teacher-generated scene instructions and ElevenLabs speech. Structural validation
does not independently establish semantic labels. Most test source-dialogue families also
occur in training, and all synthetic test voices occur in training. Live microphone quality
and unseen-dialogue generalization remain open. The [synthetic-data audit](docs/SYNTHETIC_DATA_AUDIT_2026-11-10.md)
documents the findings, proposed evaluation changes and supporting research sources.

Client/server JSONL traces live under ignored `data/runs/live/`. The
[trace summary tool](audio-bridge/summarize_live.py) separates input time, wall time, model
results, rejected edits and viewer acknowledgements. Its optional `--wandb-offline` output
stores aggregate metrics locally. A viewer acknowledgement does not prove correct pixels or
meaning. Optional `--speech-end SECONDS` applies an independently supplied reference deadline
for evaluation, excluding padded WAV silence; it never changes live inference. The
[evaluation plan](docs/STREAMING_EVALUATION.md) separates measured telemetry, manual scene
checks and proposed semantic metrics. Local adaptation experiments preserve the original
weights, and no paid cloud job was launched.
