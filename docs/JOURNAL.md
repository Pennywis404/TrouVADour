# voice-cad: journal

Everything decided, measured and learned, in order. Started 2026-10-14.
The overview is in `../README.md`; this file is the full record.

---

## 1. How the project was chosen

Goal stated by Théo: a first fine-tuning project, fast to build, that shows
real skill and is impressive enough to post on LinkedIn.

Ideas considered and why they were dropped:

| Idea | Why not |
|---|---|
| Speech-LLM "ears for $30" (projector only) | solid but not "wow" enough |
| French turn detector for voice agents | useful, not spectacular |
| Whisper fine-tune on French tech jargon | the most common LinkedIn post |
| AI that predicts the end of your sentence | not the kind of "wow" wanted |
| Live simultaneous interpreter | same |
| A. Photo + voice → replacement part that fits | dimensions from photos are hard |
| B. Design → stress simulation → redesign → load test | simulation setup is heavy |
| **C. The part takes shape while you speak** | **chosen** |

Why CAD and not Blender: CAD output is code that either runs or doesn't, with
exact dimensions, so quality is **measurable**. General LLMs often write
broken CAD code, so fine-tuning has a clear purpose. The part can be 3D
printed (printer to be rented). Blender + LLM is already a viral demo
(BlenderMCP), and "looks nice" is subjective.

Why C: it applies Théo's streaming-ASR expertise (fixed/unfixed tokens) to
geometry. Nobody else seems to do this. Running fully on a Mac means "anyone
can build things at home by talking".

## 2. Decisions

| # | Decision | Why | Rejected alternative |
|---|---|---|---|
| D1 | Voice input | Théo's domain; strongest demo | sketch → CAD |
| D2 | Runs locally on the Mac | "anyone can do it at home" story | cloud model |
| D3 | Model emits **short edits** (~15 tokens), not full programs (~300) | a full program per update takes 5–10 s; edits stay under 1 s | regenerate the whole CadQuery program |
| D4 | **English only** | better models and data → better results | French / bilingual |
| D5 | **End-to-end, option 3**: streaming encoder → **streaming CAD decoder** with its own read/write policy | **stable words ≠ stable geometry**; only the decoder knows when a *shape* is certain | (1) wait for end of sentence: not live. (2) ASR partials → LLM re-run on each partial: commits on words, recomputes everything, flickers |
| D6 | Encoder: **cache-aware streaming FastConformer** (`nvidia/stt_en_fastconformer_hybrid_large_streaming_multi`), frozen | ASR-trained features keep exact words and numbers; past frames never change; 80 ms frames | **Mimi** (codec; was the pick while French was needed, weaker content features for a small projector). **Whisper** encoder (30 s window, bidirectional: frames change when re-encoded) |
| D7 | Fusion: **MLP projector**, stack 2 frames → 6.25 Hz | keeps time alignment (needed for read/write decisions); easier to train on little data | Q-Former (fixed queries per window lose alignment) |
| D8 | LLM: **Qwen3-4B + LoRA**, MLX at inference | fits the Mac; fast enough (to be confirmed by the speed test) | 7–8B (slower), 235B (impossible locally) |
| D9 | Decoder outputs: `+ edit` (ghost), `<wait>`, `commit` / `revise` | ghost geometry = visible "unfixed" state | — |
| D10 | Training audio from macOS `say` (43 English voices) | free, offline, unlimited | real voices (later) |
| D11 | Word timestamps from the FastConformer **CTC head** (forced alignment) to interleave audio and edits | places each edit right after the words that justify it | manual alignment |
| D12 | Keep the CTC head as a side channel | debugging + a **cascade baseline** to compare against | — |
| D13 | Encoder runs on the **Mac GPU (MPS)** | measured: CPU ~300 ms/chunk, MPS ~17–20 ms/chunk (see E2) | CPU; ONNX not tried |
| D14 | Day-1 tests on the Mac, rent a GPU only for training | tests don't need a GPU | rent from the start |
| D15 | Baselines: cascade (CTC text → LLM) and Claude API | gives the "number" for the post | — |
| D16 | Renderer: **three.js** (2026-10-15, §13) | people must be able to **try** it, not only watch a video; live updates, ghost material and first-person walking come built in | Blender (nicer render, but needs an install; live updates need a custom script) |
| D17 | Training data by **distillation from GPT-6 Astra** (2026-10-15, §13) | a big model already builds three.js worlds; it writes scenes in our edit language, the small model learns to imitate. Théo states Astra's terms allow it | hand-written data; Opus 5.5 / Gemini (terms forbid training competing models, not checked in detail) |
| D18 | **Budget ≈ 0** (2026-10-15, §14). Bulk data from **Python templates**; an LLM only for ~200 "seed" examples (variety of phrasing) | 5,000 teacher scenes would cost ~$1.1k (Sol High) to ~$13k (Opus High); templates are free and their labels are exact by construction. **Revises D17**: teacher no longer fixed to Astra | paying a frontier teacher for every example |

## 3. Environment

| Item | Value |
|---|---|
| Machine | MacBook Pro 14", M5 Pro, 24 GB, macOS 26.5.2 |
| Python | **3.12** (pinned with uv; system Python is 3.14, too new for CadQuery's wheels) |
| Main env (`./`) | cadquery 2.8.0, cadquery-ocp 7.9.3.1.1, mlx 0.32.3, mlx-lm 0.32.0 |
| Encoder env (`./encoder-test/`) | nemo-toolkit 3.0.0, torch 2.14.1, soundfile 0.14.0 |

`encoder-test/` is a **separate uv project** (`--no-workspace`) so NeMo/torch
don't conflict with mlx-lm, and so two installs could run at the same time.

Setup problems hit:
- CadQuery's wheel is large; the first `uv add` **timed out**. Fixed with
  `UV_HTTP_TIMEOUT=600` (900 for NeMo).
- Network crawled at ~2.5 KB/s for about an hour (Cloudflare test: 161 B/s).
  Not the VPN: NordVPN was disconnected, and Tailscale was connected but not
  routing traffic (default route = `en0`, Wi-Fi). The Wi-Fi itself was the
  cause. Both installs finished once the connection recovered.
- To free memory for tests, these apps were quit (with Théo's OK): Linear,
  Slack, Notion, Safari. Granola refused to quit and was left running.

## 4. Experiments

### E1. CadQuery on the Mac: PASSED

`step1_test_part.py`: 40 × 20 × 5 mm plate, two 5 mm through-holes.

| Check | Result |
|---|---|
| valid solid | True |
| volume | 3803.65 mm³ (expected 3803.65) |
| bounding box | 40.0 × 20.0 × 5.0 mm |
| export | `test_part.stl` (51 KB) |

### E2. Streaming encoder on the Mac: PASSED

`encoder-test/encoder_streaming_test.py [cpu|mps]`. Streams
`test_sentence.wav` through the encoder chunk by chunk, for each supported
lookahead, and measures:
- latency per chunk;
- drift (cosine between streamed frames and a full-audio pass **with the
  same lookahead**);
- the CTC transcript.

Test audio: 9.3 s, macOS voice "Samantha", 16 kHz mono:
> "Make a plate forty millimeters by twenty, five millimeters thick, with two
> five mil holes spaced twenty four millimeters apart. No, make it sixty wide."

Model: 115M params; lookaheads (left, right frames):
[[70,13], [70,6], [70,1], [70,0]].

| lookahead | chunk | CPU / chunk | MPS / chunk (mean, max) | MPS RTF | drift cos mean / min |
|---|---|---|---|---|---|
| 1040 ms | 1120 ms | 321 ms | 53.8 / 178.1 ms | 0.048 | 1.0000 / 1.0000 |
| 480 ms | 560 ms | 318 ms | 18.3 / 75.0 ms | 0.033 | 1.0000 / 1.0000 |
| 80 ms | 160 ms | 317 ms | 19.3 / 191.7 ms | 0.120 | 1.0000 / 1.0000 |
| 0 ms | 80 ms | 302 ms | 16.6 / 196.6 ms | 0.207 | 0.9995 / 0.9766 |

Raw outputs: `encoder-test/results/2026-10-14_cpu.txt` and `2026-10-14_mps.txt`.
From now on the script writes each run's report to `encoder-test/results/` itself.

CTC transcripts (same on CPU and MPS):

```
[1040ms] make a plate forty millimeters by twenty five millimeters thick with two five mill holes spaced twenty four millimeters apart no make it sixty wide
[ 480ms] make a ped   forty millimeters by twenty five millimeters thick with two five mill holes spaced twenty four millimeters apart no make it sixty wide
[  80ms] makea played forty millimeters by twenty five millimeters thick with two five mill holes spaced twenty four millimeters apart no make it sixty wi
[   0ms] make a played forty millimeters by twenty five millimeters thick with two five mill holes spaced twenty four millimeters apart no make it sixty
```

Findings:
1. **CPU is not usable**: ~300 ms per chunk whatever the chunk size, so it's
   fixed overhead, not compute. **MPS: ~17–20 ms**, real time at every
   lookahead. Occasional MPS spikes up to ~200 ms (probably first-time kernel
   compilation for a new input shape; not verified).
2. **Caching is exact**: streamed frames equal full-pass frames (cos 1.0000)
   for lookahead ≥ 80 ms. Only 0 ms drifts slightly.
3. **Numbers are right** at every setting (forty, twenty four, five, sixty).
4. **The pause is lost in text**: "by twenty, five millimeters thick" (20, then
   5 mm thick) became "twenty five millimeters". Text can't carry that pause;
   the audio frames might. A possible argument for end-to-end. **Hypothesis,
   not tested.**
5. **First word is fragile** at low lookahead: "plate" → "ped" / "played" at
   ≤ 480 ms; correct only at 1040 ms.
6. "mil" is transcribed "mill".

Known issues and limits:
- **Last word cut off** at 80 ms and 0 ms ("sixty wi…"). Probably the
  script's end-of-stream handling, not the model. Not fixed.
- One sentence, synthetic voice: accuracy results are **optimistic**.
- Drift is measured against a full pass with the same limited context, so it
  proves the caching is exact; it does not compare to unlimited context.
- MPS run used `PYTORCH_ENABLE_MPS_FALLBACK=1`.

### E3. LLM speed on the Mac: SPEED PASSED, OUTPUT NOT CAD

`step2_speed_test.py`, run 2026-10-15, default model
`yuvit-batra/qwen2.5-coder-7b-cadquery-mlx-4bit` (Qwen2.5-Coder-7B fine-tune,
MLX 4-bit), one run, one prompt.

| Measure | Value |
|---|---|
| load | 2.7 s |
| prompt | 62 tokens (474 tok/s) |
| time to 1st token | 131 ms |
| generation | 185 tokens in 4.96 s, **38.4 tok/s** |
| peak memory | 4.5 GB |
| **~15-token edit** | **~522 ms** (estimated from tok/s, not a real edit) |

Findings:
1. **Speed is fine**: even a 7B fits the "< 1 s per edit" goal (D3). A full
   program (~185 tokens) takes ~5 s, which confirms D3.
2. **The model wrote prose, not CadQuery** ("It seems like you're describing a
   physical object…"). Not a tool-calling problem: its model card says it was
   trained with an **exact system prompt** that the script doesn't send:
   > You are a CAD design assistant. Given a description of a mechanical part,
   > respond with a complete CadQuery (Python) script that builds it. Use
   > millimeters. The script must import cadquery as cq and assign the final
   > single-solid model to a variable named `result`. Respond with only the code.

   Plus stop token `<|im_end|>`. With it, the card reports 80% executes /
   80% valid solid / 45% bbox accuracy (n=25). **Not tested here.**
3. The output was printed only, not saved to a file.

Side finding: `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` in the HF cache
is an **incomplete download** (246 MB of ~4 GB, config files only, no weights),
probably from the slow Wi-Fi on day 1. Qwen3-4B (D8) is not installed.

## 5. What was found on Hugging Face

- **Text → CadQuery with a small model already exists**:
  `yuvit-batra/qwen2.5-coder-7b-cadquery-mlx-4bit`, `Axilotal/cadquery-qwen2.5-7b-*`.
  So "I fine-tuned a model to write CAD" alone isn't original. What's new here
  is **streaming voice + live ghost/commit geometry**.
- Benchmark: `drwahl/cadqueryeval` (25 tasks + leaderboard, Oct 2026).
- Data: `filapro/cad-recode-v1.5` (~1M CadQuery programs, no text),
  `OmarK211/text-to-cadquery-v1` (text→code), `AI4Manufacturing/cadquery_edit_training`
  (edit pairs, gated). Most are cc-by-nc (non-commercial).
- Encoders: the streaming FastConformer exists only for NeMo/PyTorch.
  `mlx-community/parakeet-tdt-0.6b-v3` runs in MLX but is **offline**, not
  streaming. `kyutai/stt-1b-en_fr-mlx` / `stt-2.6b-en-mlx` are Mimi-based.

## 6. Things that turned out wrong

- *"Porting FastConformer to the Mac could take a week."* Wrong. At 115M
  params it runs directly in PyTorch on MPS, at ~18 ms per chunk (E2).
- *"Mimi is the best encoder."* Only true while French was required. Once the
  project became English-only, an ASR-trained encoder fits better (D6).
- *"The README architecture (ASR partials → LLM)."* Replaced by option 3 (D5).
- *"The CAD model doesn't write CAD because it lacks tool calling."* Wrong. It
  writes code as plain text; it needs its training system prompt (E3).
- *"Qwen3-4B is the current small Qwen."* Outdated by 2026-10: Qwen3.5
  (Feb 2026) replaces it (see §9).

## 7. Reproduce

```bash
cd ~/Documents/Project/voice-cad
uv run python step1_test_part.py                       # E1
uv run python step2_speed_test.py [model]              # E3

cd encoder-test
uv run python encoder_streaming_test.py cpu            # E2 on CPU
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python encoder_streaming_test.py mps   # E2 on GPU

# regenerate the test sentence
say -v Samantha -o test_sentence.wav --data-format=LEI16@16000 "…"
```

## 8. Open questions

- Exact edit format, including how `commit` / `revise` are written.
- Read/write policy: learned only from interleaved data, or with a fixed
  minimum delay (wait-k style)?
- ~~Real LLM speed on this Mac (E3)~~ answered: 7B ≈ 522 ms per edit (E3).
- Does the CAD 7B build the right part once given its system prompt?
- Which lookahead to use: 480 ms is real time with a big margin but loses the
  first word; 1040 ms gets it right.
- Do the audio frames really keep the "twenty, five" pause that the text loses?
- The end-of-stream truncation in the test script.
- Scope of the edit language: primitives + operations only, or also a catalog
  and a text-to-3D call (§13)?
- Where does the model run: on the Mac (D2) or on a server, so people can try
  it from a link (D16)? vLLM vs MLX at inference (D8)?
- Encoder: keep D6 or switch to Nemotron 0.6B (§13)? Not measured on the Mac.

## 9. Session 2026-10-15: model choice (Qwen vs GLM)

Question: which base LLM to install, and how to decide from Hugging Face.
Method: check five things on HF, not "which model is smartest".

| Criterion | How to check on HF | Qwen | GLM |
|---|---|---|---|
| Dense model ≤ ~9B | org model list | **Qwen3.5** 0.8 / 2 / 4 / 9B (Feb 2026), Base + Instruct | newest small one is GLM-4-9B-0414 (Apr 2025); since then GLM-4.7-Flash = 31B MoE, GLM-5.3-Flash = 321B |
| MLX port | tag `mlx` | `mlx-community/Qwen3.5-9B-MLX-4bit`, ~600k downloads on the LM Studio port | ~500 downloads, last update 2025 |
| Others fine-tune it | tag `base_model:finetune:<repo>` | many, Unsloth support | few |
| Used for this task | search "cadquery" | every CadQuery fine-tune on HF is Qwen | none |
| License | model card | Apache-2.0 | MIT |

Decision (proposed, not yet made): **Qwen3.5**. No 8B exists in the newest
line; closest is **Qwen3.5-9B** (~5.5 GB in 4-bit, estimated ~650 ms per
15-token edit from E3, **not measured**). Qwen3.8 (Aug 2026) has no small
dense model (27B and Flash-Next only).

Caveats:
- Qwen3.5 is tagged image-text-to-text (multimodal). Text-only use is fine;
  LoRA setup differs a bit from a plain text model. Not checked how much.
- `MLX-4bit` is the version that **runs** on the Mac. Training (projector +
  LoRA) would use the full `Qwen/Qwen3.5-9B` on a rented GPU, then convert.
- Qwen3.5 doesn't know CadQuery: training must teach hearing (projector) and
  the edit format (LoRA) at once. Alternative: start from the CAD 7B, which
  already knows CAD (older base, cc-by-nc).

Nothing installed.

## 10. Session 2026-10-15: feasibility and direction

### Feasibility of voice → CAD in real time (judgment, not measured)

| Level | Score /10 | Why |
|---|---|---|
| Real-time pipeline (audio → edit < 1 s) | 9 | measured: encoder ~18 ms/chunk (E2), 7B ~522 ms/edit (E3) |
| Simple parts by voice | 7 | text→CadQuery works at small size, but only ~45% correct dimensions (CAD 7B card) |
| End-to-end learned commit policy | 5 | read/write policies exist in SimulMT, but **no voice + timed CAD edit dataset exists** |
| "Build your world" (assemblies, "put it there") | 2 | beyond one model and one person |

Main risks: training data for the commit decision, and dimension accuracy.
Fallback: the cascade baseline (CTC text → LLM, D12/D15) still gives a demo.

### Ladder discussed (not started)

```
A. cascade, no training      audio → CTC text → CAD 7B → CadQuery   "is text enough?"
B. audio → CAD model         audio → encoder → projector → CAD 7B   "does audio beat text?"
C. live edits                + LoRA: edit / <wait> / commit / revise  "does it feel live?"
```

Two architectures clarified:
- (1) two models chained (Qwen3.5 with audio → partial text → CAD LLM) = the
  rejected option 2 of D5; OK only as a baseline.
- (2) one model (audio → projector → LLM + LoRA → edits → CadQuery) = D5.
  CadQuery is a geometry library, not a model; it just executes each edit.

### Scope ideas discussed

1. **Constrain to one object family** (a house with N windows): the model only
   edits parameters of a fixed `house(...)` function (~5–10 tokens), data is
   generated from templates, accuracy is exact. Feasibility ~8/10.
2. **Walk into the house**: furniture from a fixed catalog (sofas, table,
   painting) + camera commands ("on the right" → pan + zoom). Camera 9/10,
   catalog 7/10, "right of what?" 6/10 (needs camera state as input).
   CadQuery is the wrong tool for this; needs a 3D viewer (e.g. three.js).

"Wow" scoring (weights: visual 30, novelty 20, skill 20, physical 10,
shipping 20): **A printable 7.7 vs B walkable 6.6**; with visual at 50% both
tie at 7.2. Théo's view: wow = non-technical people appreciate it, and no 3D
printer is available → walkable beats printable.

Non-3D alternatives discussed: "acting before the sentence ends" as a general
paper (slides that build as you talk, forms that fill while you speak, charts
from speech). Same architecture, metrics from SimulMT (lag, accuracy) + a
revision rate.

### Direction retained (2026-10-15)

**Streaming voice → editable 3D world you can walk in and control.**

Position vs world models (Genie 3, Odyssey, SANA-WM, EchoWM): their worlds are
**pixels a model dreams up** (approximate, drift, datacenter GPU, act after the
prompt). Ours would be:

```
            GENIE-STYLE WORLD MODELS        THIS PROJECT
 input      text prompt, turn by turn       VOICE, streaming: acts before you finish
 world      pixels (dreamed, drifts)        real objects (exact, editable, persistent)
 control    "add a dragon" ≈ roughly        "two windows… no, three" = exactly three
 hardware   datacenter GPU                  the Mac, local
 timing     after the prompt                ghost while you speak → solid when sure
```

The video must show what Genie can't: exact corrections mid-sentence,
persistence, running local.

Gap check (one session of searching, not a proper review): every voice → 3D
system found is **turn-based**; streaming policies (WAIT tokens, revisions)
exist only for **translation**. The combination didn't show up.

## 11. Reading list (2026-10-15)

⭐ = first. If only three: Hikari, the incremental NLP survey, Holodeck/HDSL.

### ① When to act: read/write policies
- ⭐ **Hikari** (Mar 2026): one model, READ/WRITE encoded as a **WAIT token**;
  closest to our `<wait>`. https://arxiv.org/abs/2603.11578
- Prefix-to-prefix fine-tuning: do LLMs need architecture changes for
  streaming, or only partial-input training data? https://arxiv.org/abs/2607.13158
- Streaming translation with revisions (= our `revise`). https://arxiv.org/pdf/2609.26427
- DOA: training-free attention policy for SpeechLLMs (baseline). https://arxiv.org/abs/2605.31432
- Can Speech LLMs Think while Listening? https://arxiv.org/pdf/2510.07497

### ② Acting on partial speech: incremental understanding (metrics)
- ⭐ Incremental NLP: challenges, strategies, evaluation (survey; stability,
  revisions, timing metrics). https://arxiv.org/pdf/1805.12518
- Stability and accuracy in incremental speech recognition (Microsoft).
  https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/selfridge2011sigdial.pdf

### ③ Language → 3D rooms of real objects
- ⭐ Holodeck: LLM outputs relations, a solver places objects exactly.
  https://arxiv.org/pdf/2312.09067 — v2 with editing: https://arxiv.org/pdf/2508.05899
- ⭐ HDSL: a small DSL for rooms built for **localized edits** by LLMs.
  https://arxiv.org/pdf/2606.09738
- LLplace: layout generation and editing by dialogue. https://arxiv.org/pdf/2406.03866
- "Apples on the table?": checking a scene matches its text (accuracy metric).
  https://arxiv.org/pdf/2511.03001
- IL3D dataset (overview of LayoutGPT, Holodeck, I-Design…). https://arxiv.org/html/2510.12095v1

### ④ Competitors and closest prior work
- Genie 3 (DeepMind): real-time worlds from text + "promptable world events".
  https://deepmind.google/discover/blog/genie-3-a-new-frontier-for-world-models/
- EchoWM: input is **navigation, not voice commands**; it generates sound and
  speech, it doesn't listen. https://arxiv.org/pdf/2608.23189
- Speech-to-3D in real time (VR): full prompt first, then the object.
  https://link.springer.com/chapter/10.1007/978-3-032-31421-5_6
- Speech-driven VR world building (Stanford class report, 2024).
  https://web.stanford.edu/class/ee267/Spring2024/report_khan.pdf

## 12. Videos (2026-10-15)

Found by search, **not watched**: only titles and descriptions known.

- ⭐ Liang Huang, "Simultaneous Translation: Breakthrough and Recent Progress"
  (CVPR 2021 invited talk; inventor of wait-k). https://www.youtube.com/watch?v=c_k-PvBGanQ
- A human simultaneous interpreter at work. https://www.youtube.com/watch?v=2vfpRO2mw9k
- ⭐ Moshi (Kyutai), paper explained: listens and speaks at the same time.
  https://www.youtube.com/watch?v=PO4EO7kUUQQ
- GenDeck: Towards a HoloDeck with Text-to-3D (IEEE VR 2024). https://www.youtube.com/watch?v=KH8mFRjg49w
- Explainable CLIP-Guided 3D Scene Generation in an AI Holodeck (AAAI).
  https://www.youtube.com/watch?v=V4DnbpkmCqw
- ⭐ Genie 3, official DeepMind demo. https://www.youtube.com/watch?v=PDKhUknuQDg
- "Type a Sentence, Get a Playable 3D World in 3 Seconds" (Genie authors).
  https://www.youtube.com/watch?v=ekgvWeHidJs

No video found for Hikari or HDSL.

## 13. Session 2026-10-15 (evening): how to choose a model, direction refined

Théo's own goal for this part: **learn how to choose a model**, not only get
the answer.

### Method found online

All guides say roughly the same thing:

```
1. CONSTRAINTS      eliminate: hardware, latency, license, budget
2. SHORTLIST 3–5    public benchmarks = rough sort only
3. MODEL CARD       size / quantization, license (can differ inside one family),
                    training data, intended use, known limits
4. TEST ON YOUR DATA  ← the step every guide insists on
                    a small set of YOUR examples > any public benchmark;
                    test the exact checkpoint and quantization you will run
5. START SMALL       simplest thing that works, then scale
```

Missing from the guides: they assume the model is used as-is. Here it is
adapted (projector + LoRA), so also check: Base version available, LoRA
tooling (MLX-LM, Unsloth), already used as a base for audio+LLM models.

Sources: [HF blog](https://huggingface.co/blog/dvilasuero/choosing-best-open-source-ai-models),
[OpenHands](https://www.openhands.dev/blog/how-to-choose-open-source-llm),
[Anaconda](https://www.anaconda.com/blog/choose-open-source-ai-model-6-step-guide),
[Hamel Husain via Simon Willison](https://simonwillison.net/2024/Mar/31/your-ai-product-needs-evals).

Where the project stands: steps 1–3 done (E3, §9); **step 4 not done**
(speed measured, quality never tested on the task).

### Each part is chosen with its own criteria

```
     FROZEN                         TRAINED BY THÉO              FROZEN
audio ─▶ [ ASR encoder ] ─▶ vectors ─▶ [ projector ] ─▶ [ LLM + LoRA ] ─▶ edits ─▶ three.js
          only the encoder           small MLP         learns format
          is kept; its text                            and WHEN to act
          decoder is thrown away
          └──────── the "streaming 3D decoder" = projector + LLM + LoRA ───┘
```

- **Encoder**: quality of the vectors, true streaming (past frames never
  change), speed on the Mac. WER only measures the decoder we throw away, so
  it is an indirect hint.
- **LLM**: rule = **the smallest model that passes the task from text**.
  Shortlist one family at several sizes (e.g. Qwen3.5 2B / 4B / 9B), write ~20
  sentences → expected edits by hand, prompt with the edit format, no
  training; measure % correct edits, "no, three" handled, speed. Text is the
  easy case: a model that fails in text will fail in audio. This test is also
  rung A of the ladder (§10). Blocked on: the edit format.

### Encoder candidate: `nvidia/nemotron-speech-streaming-en-0.6b` (from the cards, not tested)

Same family as D6 (cache-aware FastConformer, same lookaheads `[70,0…13]`):
a drop-in for the E2 script.

| | D6 FastConformer | Nemotron 0.6B |
|---|---|---|
| Params | 114M | **600M** (×5) |
| Training data | "several thousand hours" | **530k h** |
| WER test-other (lookahead 1040 / 480 / 80 / 0 ms, RNNT) | 5.4 / 5.7 / 6.4 / 7.0 % | **4.84 / 5.07 / 5.57 / 6.01 %** |
| Heads | RNNT **+ CTC** | **RNNT only** |
| Punctuation | no | **yes** |
| License | CC-BY-4.0 | NVIDIA Open Model License |
| Released | Dec 2023 (paper) | Mar 2026 |
| Tested on | — | NVIDIA GPUs only |

For: ~1 point better WER at every lookahead, 100× more data; punctuation may
keep the "twenty, five" pause (§8, not checked).
Against: **no CTC head** (D11 timestamps and D12 cascade rely on it; RNNT
timestamps in NeMo not checked); ×5 size, **speed on MPS unknown** (D6:
~18 ms/chunk); memory shared with the LLM.
Not decided.

### Direction refined

Théo: **"like Gemini, but with a small model and streaming."** Gemini (the
LLM writing real three.js objects), not Genie 3 (pixels).

```
GEMINI                                   THIS PROJECT
full prompt ─▶ big model                 streaming voice ─▶ small model
            ─▶ ~1000 lines of three.js                   ─▶ edit, edit, edit…
            ─▶ world appears at once (~30 s)             ─▶ world builds during the sentence (< 1 s/edit)
```

- **three.js** (D16). Blender rejected because people must be able to try it.
- **Not limited to a catalog.** The model builds new things (a house that
  doesn't exist) by **composing**: the edit format is a small **construction
  language**, a compressed three.js. Two rules: each line is short (~10
  tokens, D3); the world is valid after every line (so it can be shown as a
  ghost at any time).
- Levels discussed (scope not decided):
  ```
  1. CATALOG      "sofa", "window"              ready-made objects only
  2. PRIMITIVES   box, cylinder, sphere…         assemble shapes
  3. OPERATIONS   extrude, cut, repeat, group,   a construction LANGUAGE
                  materials, lights, terrain…
  4. GENERATION   + gen "dragon statue"          another model (text-to-3D, e.g.
                                                 Hunyuan3D) makes the mesh in a few s
  ```
- The model learns **WHAT** (which brick), **HOW** (parameters), **WHERE**
  (placement), **WHEN** (`<wait>` / commit / revise).
- Draft timeline (not a decision):
  ```
  "make a house"     + house h1              ghost house
  "with two"         <wait>                  (two what?)
  "windows"          + h1.windows=2
  "no, three"        revise h1.windows=3
  (pause)            commit h1               solid
  ```

Open tension: "people try it from a link" (D16) vs "runs on the Mac" (D2).
Doesn't change the format or the LLM choice; changes the story.

### three.js benchmarks: found, but they measure something else

- [3JSBench](https://discourse.threejs.org/t/3jsbench-a-benchmark-for-llm-generated-three-js-objects/95137):
  people prefer Opus 5.5's objects; Astra is most often correct.
- [WorldBench](https://arxiv.org/abs/2610.10622) (Oct 2026): whole three.js
  worlds; only 5 big models (Fable 5.1, GPT-6 Astra, Kimi K3, Grok 4.7,
  Gemini 3.1 Pro).
- **No small open model ranked.** And they measure writing **full** three.js
  code (~1000+ tokens ≈ 25 s+ at 38 tok/s, estimated), which D3 rejects. So
  "the best LLM at three.js" is not the right question for the small model;
  it **is** the right question for the **teacher** (D17).
- Closest prior work (turn-based, no streaming):
  [LLplace](https://arxiv.org/html/2406.03866v1) (Llama3 lightly fine-tuned to
  generate and **edit rooms by dialogue**, JSON, 3D-Front),
  [SceneLM](https://preview.aclanthology.org/ingest-acl/2026.findings-acl.2116/)
  (JSON layouts), HDSL (§11).

### Distillation from Astra (D17)

```
TEACHER (GPT-6 Astra)                    STUDENT (Qwen + LoRA)
 writes three.js scenes
   ▼
 extract the bricks that recur  ─▶  edit language
   ▼
 rewrites scenes IN that language  ─▶  training data
```

Note: Anthropic, OpenAI and Google terms forbid using outputs to train a
competing model. Théo says Astra is fine for this project; not checked here.
Open-weight teachers (e.g. Kimi K3) are the no-ambiguity alternative.

~~Next small step: ask Astra for 3 scenes.~~ Done differently, for free: see §14.

### vLLM and streaming (to look at later)

Théo plans to serve with **vLLM**. Two meanings of "streaming":
- **output** streaming (tokens come out one by one): standard, not enough;
- **input** streaming (word → reply → word → reply, same session): what this
  project needs.

Found ([vLLM blog, 2026-01-31](https://vllm.ai/blog/2026-01-31-streaming-realtime),
[PR #28973](https://github.com/vllm-project/vllm/pull/28973)):
- vLLM supports **streaming input** natively: `AsyncLLM.generate()` takes an
  async generator of `StreamingInput` chunks; one long-lived session; KV cache
  kept, so a new chunk costs only that chunk. WebSocket `/v1/realtime` exists
  (made for audio).
- After each chunk the model generates **exactly `max_tokens`**; the last
  token is discarded. Our model emits 1 token (`<wait>`) or ~10 (an edit):
  whether a stop token ends a chunk early is **not checked**.
- "One cannot simply take an arbitrary causal model and expect it to perform
  well in a streaming setting": the model must be **trained** for it (our LoRA).
- Idle sessions are not preempted (they hold memory).
- On the Mac: [vllm-metal](https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0)
  (Sept 2026, MLX + Metal). Streaming input support there **unknown**. vLLM
  replaces MLX-LM from D8; it fits a server better (link for people to try).

Test proposed, not run: send the test sentence word by word to a small Qwen,
compare time per word with streaming input vs re-sending the full prompt.
Hypothesis: constant vs growing.

### Teaching the model to stream: simple mechanics, hard data

- **Simple**: it is normal fine-tuning (LoRA) on sequences where input and
  output are **interleaved** in time (as in Hikari's WAIT token, §11):
  ```
  [audio "make a house"] + house h1 [audio "with two"] <wait> [audio "windows"] + h1.windows=2
  [audio "no, three"] revise h1.windows=3 [pause] commit h1
  ```
- **Hard**: making those examples. No voice + timed-edit dataset exists (§10).
  Pipeline:
  ```
  1. Astra writes       sentence + edits         (with hesitations and corrections on purpose)
  2. say                sentence → audio         (D10)
  3. CTC alignment      time of each word        (D11)
  4. a RULE places      each edit right after the word that justifies it
  ```
- Traps (all in step 4):
  - *When is it certain?* After "two", "two what?". Rule: emit once all the
    edit's parameters have been heard. The model will learn **only that rule**.
  - *Corrections* ("no, three") never appear by chance: the teacher must write
    them on purpose.
  - *Own mistakes*: in training the past is always perfect; in use the model
    sees its own past errors.
- Fallback: a **fixed delay** (wait-k, from simultaneous translation): always
  act N words late, no policy to learn. Less smart, works without one.

Summary: training takes about a day; **making the data is the core of the
project** (the main risk already noted in §10, feasibility 5/10).

## 14. Session 2026-10-15 (night): budget, teacher ranking, first brick list

### Teacher ranking: threejseval.com

Blind human votes on finished three.js scenes, 16 prompts, 25,410 votes
(screenshot by Théo, 2026-10-15). Measures **visual preference**, not
correctness.

| # | Model | Elo | Cost / scene |
|---|---|---|---|
| 1 | Opus 5.5 High | 2071 | $2.67 |
| 2 | GPT-6.1 Sol High | 1984 | $0.22 |
| 3 | Opus 5.5 Medium | 1893 | $1.22 |
| 4 | GPT-6 Astra Medium | 1884 | $0.77 |
| 5 | Fable 5.1 High | 1866 | $4.66 |
| — | Muse Spark 1.3 (best Elo per $) | 1439 | $0.002 |

### Budget ≈ 0 (D18)

Théo: the process must cost next to nothing. Plan:

```
LLM (few calls)                      PYTHON TEMPLATES (free, unlimited)
~200 seed examples            ──▶    swap numbers, objects, colors, positions,
varied phrasing, hesitations,        corrections…  ──▶ 5,000–50,000 examples
"no, three"                          labels exact by construction
```

| Step | Near-free option | Cost (estimated) |
|---|---|---|
| Seeds | Muse Spark 1.3 (~$0.40 for 200) or a local Qwen | $0–1 |
| Bulk examples | Python templates | $0 |
| Audio | `say` (D10) | $0 |
| Alignment | CTC (D11), on the Mac | $0 |
| Training | MLX LoRA on the Mac (slow) or a few rented GPU hours | $0–~20 |

### First brick list (from 3 teacher scenes)

Instead of paying Astra, Claude (Opus 5.5) wrote the 3 scenes in this
session: `teacher-samples/opus_house.html`, `opus_garden.html`,
`opus_castle.html` (150–200 lines each, single HTML, three.js 0.160 from a
CDN, primitives only, orbit controls). **Not opened in a browser yet.**
Then every `new THREE.X` and common operation was counted.

What recurs, and the brick it becomes:

| Group | Counted in the 3 scenes | Brick |
|---|---|---|
| Shapes | BoxGeometry ×24, CylinderGeometry ×6, PlaneGeometry ×3, ConeGeometry ×2, SphereGeometry ×2, ExtrudeGeometry ×2 (gable roof, arched gate), RingGeometry ×1, IcosahedronGeometry ×1 | `box`, `cylinder` (cone = cylinder with top radius 0), `sphere`, `plane`, `extrude(profile)` |
| Material | MeshStandardMaterial ×28: color, sometimes roughness / metalness / opacity | `color` + `finish` (matte / glass / metal) |
| Placement | position ×51, rotation ×11, scale ×1 | `move`, `rotate`, `scale` |
| Structure | Group ×7, `add` ×52 | `group` (parent / child) |
| Repetition | 21 `for` loops, 7 functions (`makeWindow`, `tower`, `makeTree`, `wall`, `crenellate`, `fenceSide`, `flowerBed`) | `define` (reusable component), `repeat` n in a line / in a circle |
| Scene | lights, fog, background | 1–2 settings (e.g. day / night) |
| **Total** | | **≈ 15 bricks** |

Not in the language (the interpreter handles it): renderer, camera,
controls, shadows, resize, render loop. About a third of each file, the
same in all 3. Rare and left out for now: InstancedMesh (performance only),
flag animation, `Math.random`, holes in shapes.

Findings:
1. **Hypothesis holds**: ~15 bricks cover these 3 scenes.
2. **The key finding is loops + functions.** A big model doesn't place 40
   objects one by one: it defines a component (`tower`) and repeats it ("4
   towers at the corners"). So the language needs `define` and `repeat`. This
   is also what keeps edits short (D3): "four round towers" = **one line**
   creating dozens of objects.

Bias, to take seriously:
- **One teacher** (Claude), 3 scenes, one coding style.
- The scenes were written **knowing the hypothesis**: possible unintended
  bias towards confirming it. Scenes from another model would be a fairer test.
