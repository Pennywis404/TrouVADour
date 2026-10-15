# voice-cad

Talk to your Mac and watch a part take shape while you speak.
Fully local, English, no CAD skills needed. The result can be 3D printed.

## The idea: simultaneous speech-to-CAD

One end-to-end model listens to the audio stream and **decides by itself
when a shape is certain enough to build**, the way a simultaneous interpreter
decides when to start translating.

Stable words don't mean stable geometry:

```
"…two five mil holes…"     → words stable, but how far apart? not decidable yet
"…No, make it sixty wide." → stable words that REWRITE an earlier edit
```

So the commit decision lives in the **CAD decoder**, not in the ASR.

## Architecture

```
mic 16 kHz
  │
  ▼
FastConformer, cache-aware streaming (FROZEN, English)
  │  80 ms frames · lookahead 480 or 1040 ms · past frames never change
  │  runs in PyTorch on the Mac GPU (MPS): ~18 ms per chunk
  ├──────────────► CTC head → text (side channel: debugging, word timestamps,
  │                                  cascade baseline)
  ▼
MLP projector (TRAINED), stack 2 frames → 6.25 Hz
  │  per-frame MLP, keeps time alignment (needed for read/write decisions)
  ▼
Qwen3-4B (LoRA; MLX at inference)
  │  new frames appended to the KV cache, nothing recomputed
  │  at each chunk, emits one of:
  │    + edit          → GHOST geometry (tentative)
  │    <wait>          → listen for more
  │    commit / revise → ghost becomes SOLID, or is replaced
  ▼
CadQuery → 3D view
```

Edits are short (~15 tokens) instead of full programs (~300 tokens), so
each decision stays well under a second:

```
+ hole(d=5, at=(-12, 0))
~ plate.width = 60
```

## Training data

The decoder must learn **when** to write, so examples interleave audio and
edits in time:

```
[audio 0–1.2 s] <wait> [audio 1.2–2.0 s] + plate(40, 20, 5) [audio 2.0–3.1 s] <wait> …
```

How to build them:
1. Text descriptions + edit sequences (from the CadQuery datasets below).
2. Audio from text with macOS `say` (43 English voices, free, offline);
   too clean to be the only source, but a free first batch.
3. Word timestamps from the FastConformer CTC head (forced alignment) →
   place each edit right after the words that justify it.

## Target setup

| Part         | Choice                                                  |
|--------------|---------------------------------------------------------|
| Machine      | MacBook Pro M5 Pro, 24 GB (runs everything locally)     |
| Language     | English only                                            |
| Encoder      | `nvidia/stt_en_fastconformer_hybrid_large_streaming_multi` (frozen, 115M), PyTorch on MPS |
| Fusion       | MLP projector (trained)                                 |
| LLM          | Qwen3-4B, LoRA                                          |
| CAD kernel   | CadQuery (Python 3.12)                                  |
| Training     | rented GPU (1 × L40S/A100/H100)                         |
| Baselines    | cascade (CTC text → LLM) and Claude API                 |

## Resources found on Hugging Face

| What | Repo | Note |
|---|---|---|
| Streaming encoder | `nvidia/stt_en_fastconformer_hybrid_large_streaming_multi` | cache-aware, NeMo |
| Benchmark | `drwahl/cadqueryeval` | 25 text→part tasks, with a leaderboard |
| Existing fine-tune | `yuvit-batra/qwen2.5-coder-7b-cadquery-mlx-4bit` | 7B, MLX, full programs |
| Existing fine-tune | `Axilotal/cadquery-qwen2.5-7b-v5.3-hardened` | 7B, full programs |
| CadQuery programs | `filapro/cad-recode-v1.5` | ~1M programs, code only, no text |
| Text → CadQuery | `OmarK211/text-to-cadquery-v1` | 1–10k pairs |
| Edit pairs | `AI4Manufacturing/cadquery_edit_training` | gated |

Most CAD datasets are **non-commercial** (cc-by-nc): fine for a demo, not for
a product. Data quality not checked yet.

## Status

Full details, numbers and decision log: **[docs/JOURNAL.md](docs/JOURNAL.md)**.

- [x] **CadQuery works on the Mac.** `step1_test_part.py` builds a
      40 × 20 × 5 mm plate with two 5 mm holes. Valid solid, volume exactly as
      expected (3803.65 mm³), exported to `test_part.stl`.
- [x] **Streaming encoder works on the Mac.** `encoder-test/encoder_streaming_test.py`.
      On the Mac GPU (MPS): ~17–20 ms per chunk, real time at every lookahead
      (CPU: ~300 ms, too slow). Streamed frames equal a full pass (cos 1.0000
      for lookahead ≥ 80 ms). Numbers transcribed correctly, but "twenty, five"
      became "twenty five" (the pause is lost in text). One synthetic sentence
      only.
- [ ] **LLM speed on the Mac.** `step2_speed_test.py` written, not run yet.

## Files

```
voice-cad/
├── README.md                    this overview
├── docs/JOURNAL.md              full record: decisions, results, mistakes
├── step1_test_part.py           CadQuery test (done)
├── test_part.stl                its output
├── step2_speed_test.py          LLM speed test (not run yet)
├── main.py                      uv scaffold, unused
└── encoder-test/                separate env (NeMo + torch)
    ├── encoder_streaming_test.py   streaming encoder test (done)
    ├── test_sentence.wav           9.3 s test sentence (macOS voice)
    └── results/                    raw output of each run (<date>_<device>.txt)
```

## Open questions

- Exact edit format, including how `commit` / `revise` are written.
- Read/write policy: learned only from the interleaved data, or with a fixed
  minimum delay (wait-k style)?
- Real LLM speed on this Mac (tokens/s), which sets the model size.
- Lookahead: 480 ms is real time with margin but misses the first word;
  1040 ms gets it right.
- Do the audio frames keep the "twenty, five" pause that the text loses?
