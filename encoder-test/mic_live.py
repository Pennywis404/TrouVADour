"""Live mic test: what does the streaming FastConformer write while you speak?

Mic (ffmpeg, 16 kHz mono) -> features -> cache-aware encoder step -> CTC greedy text,
printed live. Ctrl+C to stop; the transcript is saved to results/<date>_mic_live.txt.

Usage: PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python mic_live.py [mps|cpu] [right_context]
  right_context = lookahead frames of 80 ms (one of the model's supported values, default 6)
"""
import copy
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import nemo.collections.asr as nemo_asr
from omegaconf import OmegaConf

MODEL = "nvidia/stt_en_fastconformer_hybrid_large_streaming_multi"
DEVICE = sys.argv[1] if len(sys.argv) > 1 else "mps"
RIGHT = int(sys.argv[2]) if len(sys.argv) > 2 else 6
SR = 16000
READ_MS = 40  # audio read from the mic per loop
SAFE_FRAMES = 4  # last feature frames can still change (STFT padding at the edge)


def first_or_rest(v, first):
    return (v[0] if first else v[1]) if isinstance(v, list) else v


model = nemo_asr.models.ASRModel.from_pretrained(MODEL, map_location=DEVICE)
model.eval()
model.change_decoding_strategy(decoder_type="ctc")
att = next((a for a in model.encoder.att_context_size_all if a[1] == RIGHT), None)
if att is None:
    sys.exit(f"right_context must be one of {[a[1] for a in model.encoder.att_context_size_all]}")
model.encoder.set_default_att_context_size(att)
model.encoder.setup_streaming_params()
cfg = model.encoder.streaming_cfg

# Same preprocessor as the model, no dither, run on CPU (STFT), features moved to DEVICE.
pcfg = copy.deepcopy(model._cfg.preprocessor)
OmegaConf.set_struct(pcfg, False)
pcfg.dither = 0.0
pcfg.pad_to = 0
pre = model.from_config_dict(pcfg).eval()

# A wav path as 3rd argument replays that file at real-time speed instead of the mic (self-check).
source = ["-re", "-i", sys.argv[3]] if len(sys.argv) > 3 else ["-f", "avfoundation", "-i", ":0"]
mic = subprocess.Popen(
    ["ffmpeg", "-hide_banner", "-loglevel", "error", *source,
     "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
    stdout=subprocess.PIPE,
)

audio = np.zeros(0, dtype=np.float32)
frames = []  # encoder outputs, (1, D, n) each
idx = 0  # next feature frame to encode
c_ch, c_t, c_len = model.encoder.get_initial_cache_state(batch_size=1)
step_ms, text = [], ""


def encode(feats, ready, last=False):
    """Encode every full chunk available before frame `ready`; True if new frames came out."""
    global idx, c_ch, c_t, c_len
    changed = False
    while True:
        first = idx == 0
        chunk = first_or_rest(cfg.chunk_size, first)
        if idx + chunk > ready:
            return changed
        cache_n = first_or_rest(cfg.pre_encode_cache_size, first)
        x = feats[:, :, idx:idx + chunk]
        ctx = feats[:, :, max(0, idx - cache_n):idx]
        pad = torch.zeros(1, x.size(1), cache_n - ctx.size(-1))
        x = torch.cat([pad, ctx, x], dim=-1).to(DEVICE)
        t0 = time.perf_counter()
        enc, enc_len, c_ch, c_t, c_len = model.encoder.cache_aware_stream_step(
            processed_signal=x,
            processed_signal_length=torch.tensor([x.size(-1)], device=DEVICE),
            cache_last_channel=c_ch, cache_last_time=c_t, cache_last_channel_len=c_len,
            keep_all_outputs=last and idx + 2 * chunk > ready,
            drop_extra_pre_encoded=0 if first else cfg.drop_extra_pre_encoded,
        )
        if DEVICE == "mps":
            torch.mps.synchronize()
        step_ms.append((time.perf_counter() - t0) * 1000)
        frames.append(enc[:, :, :int(enc_len[0])])
        idx += first_or_rest(cfg.shift_size, first)
        changed = True


def show():
    global text
    allf = torch.cat(frames, dim=-1)
    logp = model.ctc_decoder(encoder_output=allf)
    hyp = model.ctc_decoding.ctc_decoder_predictions_tensor(
        decoder_outputs=logp, decoder_lengths=torch.tensor([allf.size(-1)], device=DEVICE),
        return_hypotheses=False,
    )[0]
    text = hyp.text if hasattr(hyp, "text") else hyp
    print(f"\r\033[K{text[-110:]}  [{step_ms[-1]:.0f} ms]", end="", flush=True)


print(f"device {DEVICE} | lookahead {att[1] * 80} ms | parle (Ctrl+C pour arrêter)\n")

try:
    with torch.inference_mode():
        while True:
            raw = mic.stdout.read(SR * READ_MS // 1000 * 2)
            if not raw:
                break
            audio = np.concatenate([audio, np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768])
            sig = torch.from_numpy(audio)[None]
            feats, flen = pre(input_signal=sig, length=torch.tensor([sig.size(1)]))
            ready = int(flen[0]) - SAFE_FRAMES

            changed = encode(feats, ready)
            if changed:
                show()
except KeyboardInterrupt:
    pass
finally:
    mic.terminate()

# Flush: encode the audio tail (the last lookahead) that live mode was still waiting on.
with torch.inference_mode():
    sig = torch.from_numpy(audio)[None]
    feats, flen = pre(input_signal=sig, length=torch.tensor([sig.size(1)]))
    pad = 2 * first_or_rest(cfg.chunk_size, False)
    feats = torch.cat([feats, torch.zeros(1, feats.size(1), pad)], dim=-1)
    if encode(feats, int(flen[0]) + pad, last=True):
        show()

secs = len(audio) / SR
avg = sum(step_ms[1:]) / max(1, len(step_ms) - 1)
report = (
    f"# mic live test, {datetime.now():%Y-%m-%d %H:%M}, device {DEVICE}, lookahead {att[1] * 80} ms\n"
    f"audio {secs:.1f} s | {len(step_ms)} encoder steps | {avg:.1f} ms/step\n\n{text}\n"
)
print("\n\n" + report)
out = Path(__file__).parent / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_mic_live.txt"
out.parent.mkdir(exist_ok=True)
out.write_text(report)
print(f"saved: {out}")
