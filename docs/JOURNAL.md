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
