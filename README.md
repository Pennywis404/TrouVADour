# TrouVADour

You talk, and a 3D scene builds itself while you're still talking.

Say "a red ball, no, make it blue, and put two boxes next to it" and the ball
shows up as soon as you say "ball", changes color when you correct yourself,
and the boxes appear right after. You don't wait for the end of the sentence.

It runs on a Mac, offline, in English.

## Voice or text

You can use it two ways in the viewer:

- **Speak**: click 🎤 and talk. Chrome turns your speech into words, and each
  word goes to the model as soon as it's stable.
- **Type**: write in the text box. Each space sends the word you just typed.

Both go through the same model, word by word. Voice is the point of the
project; typing is there to test without a mic.

## How it works

```
 you speak  ──► speech-to-text ──┐
                                 ├──► one word at a time
 you type   ─────────────────────┘
                                          │
                                          ▼
                       Qwen3-4B + LoRA (MLX, on the Mac)
                       after each word it writes one of:
                         <wait>      not sure yet, keep listening
                         + edit      new shape, shown as a ghost
                         revise      "no, I mean..." fixes the ghost
                         commit      the ghost becomes solid
                                          │
                                          ▼
                              three.js scene in the browser
```

The model doesn't rewrite the whole scene each time. It writes small edits:

```
| another -> <wait>
| buoy    -> + buoy2: copy of=buoy1
| it      -> buoy2.at=near(buoy1)
| smaller -> buoy2.scale=0.8 ; commit buoy2
```

The hard part is knowing **when** to act. "Five" might be followed by
"no, four", so the model has to learn when a word is safe to build on and when
to wait.

The edit language (boxes, cylinders, spheres, copies, rows, mirrors, moves...)
is in [data-gen/spec_v0.3.md](data-gen/spec_v0.3.md).

## Where it's at

| Step | State |
|---|---|
| Edit language and three.js interpreter | done, v0.3 |
| Training data | ~1,000 spoken-style requests written by Claude Opus, checked by a validator, then cut word by word |
| Model | first LoRA trained (Qwen3-4B, 500 steps, ~16 min on the Mac) |
| Live demo (voice + text) | works, ~0.3 s per word |
| Streaming speech model on the Mac | tested on its own (FastConformer, ~20 ms per chunk), not plugged into the demo yet |

First results, checkpoint `v1-450` on 50 held-out examples:

- 46/50 outputs are valid edits
- 46 of the 163 expected edits are found (28%)
- 4/50 examples fully right, at the right word

So it speaks the language, but it's not good yet. Known problems are listed in
[docs/preflight_20261017.md](docs/preflight_20261017.md) (sections 5 and 8),
for example: Chrome writes "79" where the training data says "seventy nine",
and drops the "um"s.

## Run it

You need a Mac with Apple Silicon, [uv](https://docs.astral.sh/uv/), and Chrome
for the mic. The trained weights aren't in the repo (too big), so train them
first:

```bash
uv run python -m mlx_lm lora --config data-gen/lora_v1.json
```

Then start the live server and open the viewer:

```bash
cd data-gen && uv run python live_server.py --adapter ../adapters/v1
```

Open http://127.0.0.1:8765/viewer/, then click 🎤 or type.

Score a model on the test set:

```bash
cd data-gen && uv run python evaluate.py ../data/train/20261017-174314-norm --adapter ../adapters/v1 --limit 50
```

## Files

```
viewer/            three.js page: replays training examples, live mode (mic + text)
data-gen/          data generation, validation, training config, live server, evaluation
data/              generated examples and train/valid/test splits
adapters/          LoRA configs (weights stay local)
encoder-test/      streaming speech model tests (FastConformer, live mic)
teacher-samples/   scenes written by Claude Opus, used as a reference
docs/JOURNAL.md    every decision, result and mistake, in order
```

## Background

It started as voice to CAD for 3D printing (CadQuery). It moved to three.js
scenes because they're easier to see and to generate data for. The full story
is in [docs/JOURNAL.md](docs/JOURNAL.md).
