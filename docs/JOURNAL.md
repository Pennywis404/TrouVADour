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

### E3. LLM speed on the Mac: NOT RUN YET

`step2_speed_test.py` is written (load time, time to first token, tokens/s,
peak memory, estimated time for a ~15-token edit) but hasn't been run.
Default model: `yuvit-batra/qwen2.5-coder-7b-cadquery-mlx-4bit`; another one
can be passed as an argument.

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

## 7. Reproduce

```bash
cd ~/Documents/Project/voice-cad
uv run python step1_test_part.py                       # E1
uv run python step2_speed_test.py [model]              # E3 (not run yet)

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
- Real LLM speed on this Mac (E3), which sets the model size.
- Which lookahead to use: 480 ms is real time with a big margin but loses the
  first word; 1040 ms gets it right.
- Do the audio frames really keep the "twenty, five" pause that the text loses?
- The end-of-stream truncation in the test script.
