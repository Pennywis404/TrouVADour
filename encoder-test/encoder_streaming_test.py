"""Encoder streaming test: how does the cache-aware FastConformer behave on this Mac?

For each lookahead setting, streams test_sentence.wav chunk by chunk and measures:
  1. latency  - encoder time per chunk vs. the audio duration of that chunk
  2. drift    - streamed frame embeddings vs. one full-audio pass (same lookahead)
  3. numbers  - CTC transcript of the streamed embeddings

Usage: uv run python encoder_streaming_test.py [cpu|mps]
Each run also writes its report to results/<date>_<time>_<device>.txt.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
import nemo.collections.asr as nemo_asr
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

MODEL = "nvidia/stt_en_fastconformer_hybrid_large_streaming_multi"
AUDIO = "test_sentence.wav"
DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
FRAME_MS = 80  # one encoder output frame


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def ctc_text(model, encoded, encoded_len):
    log_probs = model.ctc_decoder(encoder_output=encoded)
    hyps = model.ctc_decoding.ctc_decoder_predictions_tensor(
        decoder_outputs=log_probs, decoder_lengths=encoded_len, return_hypotheses=False
    )
    h = hyps[0]
    return h.text if hasattr(h, "text") else h


model = nemo_asr.models.ASRModel.from_pretrained(MODEL, map_location=DEVICE)
model.eval()
model.change_decoding_strategy(decoder_type="ctc")
print(f"device: {DEVICE} | params: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
print(f"supported lookaheads (left, right frames): {model.encoder.att_context_size_all}\n")

rows = []
with torch.inference_mode():
    for att in model.encoder.att_context_size_all:
        model.encoder.set_default_att_context_size(att)
        lookahead_ms = att[1] * FRAME_MS

        # --- streaming pass ---------------------------------------------------
        buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False)
        buf.append_audio_file(AUDIO, stream_id=-1)
        c_ch, c_t, c_len = model.encoder.get_initial_cache_state(batch_size=1)

        frames, step_ms, step_frames = [], [], []
        for step, (chunk, chunk_len) in enumerate(buf):
            drop = 0 if step == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded
            sync()
            t0 = time.perf_counter()
            enc, enc_len, c_ch, c_t, c_len = model.encoder.cache_aware_stream_step(
                processed_signal=chunk,
                processed_signal_length=chunk_len,
                cache_last_channel=c_ch,
                cache_last_time=c_t,
                cache_last_channel_len=c_len,
                keep_all_outputs=buf.is_buffer_empty(),
                drop_extra_pre_encoded=drop,
            )
            sync()
            step_ms.append((time.perf_counter() - t0) * 1000)
            n = int(enc_len[0])
            step_frames.append(n)
            frames.append(enc[:, :, :n])

        streamed = torch.cat(frames, dim=-1)  # (1, D, T)
        streamed_len = torch.tensor([streamed.size(-1)], device=streamed.device)

        # --- full-audio pass (same lookahead) -----------------------------------
        signal, signal_len = buf.get_all_audios()
        full, full_len = model.encoder(audio_signal=signal, length=signal_len)

        T = min(streamed.size(-1), int(full_len[0]))
        cos = F.cosine_similarity(streamed[0, :, :T], full[0, :, :T], dim=0)

        # skip the first (warm-up) step for latency stats
        lat = step_ms[1:] or step_ms
        chunk_audio_ms = max(step_frames[1:] or step_frames) * FRAME_MS
        rows.append(
            dict(
                lookahead_ms=lookahead_ms,
                chunk_audio_ms=chunk_audio_ms,
                mean_ms=sum(lat) / len(lat),
                max_ms=max(lat),
                cos_mean=cos.mean().item(),
                cos_min=cos.min().item(),
                n_frames=T,
                text=ctc_text(model, streamed, streamed_len),
            )
        )

lines = [
    f"# E2 encoder streaming test, {datetime.now():%Y-%m-%d %H:%M}, audio: {AUDIO}",
    f"device: {DEVICE} | params: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M",
    f"supported lookaheads (left, right frames): {model.encoder.att_context_size_all}",
    "",
    f"{'lookahead':>10} {'chunk':>7} {'enc mean':>9} {'enc max':>8} {'RTF':>6} {'drift cos mean/min':>20}",
]
for r in rows:
    rtf = r["mean_ms"] / r["chunk_audio_ms"]
    lines.append(
        f"{r['lookahead_ms']:>8}ms {r['chunk_audio_ms']:>5}ms {r['mean_ms']:>7.1f}ms {r['max_ms']:>6.1f}ms "
        f"{rtf:>6.3f} {r['cos_mean']:>12.4f} / {r['cos_min']:.4f}"
    )
lines += ["", "CTC transcripts (streamed):"]
lines += [f"  [{r['lookahead_ms']:>4}ms] {r['text']}" for r in rows]

report = "\n".join(lines) + "\n"
print(report)

out = Path(__file__).parent / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_{DEVICE}.txt"
out.parent.mkdir(exist_ok=True)
out.write_text(report)
print(f"saved: {out}")
