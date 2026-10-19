"""Live mic client for the audio model: streaming FastConformer (480 ms look-ahead) + CTC words as
word-end signal. Each time a word is finished, the encoder frames since the previous word are sent
to live_server_audio.py, which answers with the edits (shown here and in the viewer).

A word counts as finished when the CTC writes the next one, or after PAUSE_S without change.
("um"/"uh" are often not written by the CTC: their audio still goes with the next word.)

Usage (server already running):
  cd encoder-test && PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python ../audio-bridge/live_mic.py
  ... or replay a file instead of the mic:  ... live_mic.py ../audio-bridge/c1.wav
"""
import base64
import copy
import json
import subprocess
import sys
import time
import urllib.request

import numpy as np
import torch
import nemo.collections.asr as nemo_asr
from omegaconf import OmegaConf

MODEL = "nvidia/stt_en_fastconformer_hybrid_large_streaming_multi"
SERVER = "http://127.0.0.1:8765"
DEVICE, RIGHT, SR = "mps", 6, 16000
READ_MS = 40
SAFE_FRAMES = 4  # last feature frames can still change (STFT padding at the edge)
PAUSE_S = 0.8


def first_or_rest(v, first):
    return (v[0] if first else v[1]) if isinstance(v, list) else v


def post(path, body):
    req = urllib.request.Request(SERVER + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


model = nemo_asr.models.ASRModel.from_pretrained(MODEL, map_location=DEVICE)
model.eval()
model.change_decoding_strategy(decoder_type="ctc")
att = next(a for a in model.encoder.att_context_size_all if a[1] == RIGHT)
model.encoder.set_default_att_context_size(att)
model.encoder.setup_streaming_params()
cfg = model.encoder.streaming_cfg
pcfg = copy.deepcopy(model._cfg.preprocessor)
OmegaConf.set_struct(pcfg, False)
pcfg.dither, pcfg.pad_to = 0.0, 0
pre = model.from_config_dict(pcfg).eval()

source = ["-re", "-i", sys.argv[1]] if len(sys.argv) > 1 else ["-f", "avfoundation", "-i", ":0"]
mic = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", *source, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                       stdout=subprocess.PIPE)

audio = np.zeros(0, dtype=np.float32)
frames = []  # encoder outputs (1, D, n)
idx = 0
c_ch, c_t, c_len = model.encoder.get_initial_cache_state(batch_size=1)
sent_words, sent_frames, last_change, last_text = 0, 0, time.time(), ""


def encode(feats, ready):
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
        x = torch.cat([torch.zeros(1, x.size(1), cache_n - ctx.size(-1)), ctx, x], dim=-1).to(DEVICE)
        enc, enc_len, c_ch, c_t, c_len = model.encoder.cache_aware_stream_step(
            processed_signal=x, processed_signal_length=torch.tensor([x.size(-1)], device=DEVICE),
            cache_last_channel=c_ch, cache_last_time=c_t, cache_last_channel_len=c_len,
            keep_all_outputs=False, drop_extra_pre_encoded=0 if first else cfg.drop_extra_pre_encoded)
        frames.append(enc[:, :, :int(enc_len[0])])
        idx += first_or_rest(cfg.shift_size, first)
        changed = True


def ctc_words():
    allf = torch.cat(frames, dim=-1)
    hyp = model.ctc_decoding.ctc_decoder_predictions_tensor(
        decoder_outputs=model.ctc_decoder(encoder_output=allf),
        decoder_lengths=torch.tensor([allf.size(-1)], device=DEVICE), return_hypotheses=False)[0]
    return (hyp.text if hasattr(hyp, "text") else hyp).split()


def send(word):
    """Frames since the previous word -> server."""
    global sent_frames, sent_words
    allf = torch.cat(frames, dim=-1)[0].T.float().cpu().numpy().astype(np.float16)  # (T, 512)
    new = allf[sent_frames:]
    sent_frames, sent_words = len(allf), sent_words + 1
    r = post("/api/frames", {"frames": base64.b64encode(new.tobytes()).decode(), "n": len(new), "word": word})
    print(f"{word:>12} -> {' ; '.join(r['edits']) or '<wait>'}   ({r['seconds']} s)", flush=True)


print(f"lookahead {RIGHT * 80} ms | speak (Ctrl+C to stop)\n", flush=True)
try:
    with torch.inference_mode():
        while True:
            raw = mic.stdout.read(SR * READ_MS // 1000 * 2)
            if not raw:
                break
            audio = np.concatenate([audio, np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768])
            sig = torch.from_numpy(audio)[None]
            feats, flen = pre(input_signal=sig, length=torch.tensor([sig.size(1)]))
            if encode(feats, int(flen[0]) - SAFE_FRAMES):
                words = ctc_words()
                if " ".join(words) != last_text:
                    last_text, last_change = " ".join(words), time.time()
                while sent_words < len(words) - 1:  # every word but the last is finished
                    send(words[sent_words])
            if frames and sent_words < len(last_text.split()) and time.time() - last_change > PAUSE_S:
                send(last_text.split()[sent_words])  # a pause ends the last word
    for w in last_text.split()[sent_words:]:  # end of a replayed file: flush the remaining words
        send(w)
except KeyboardInterrupt:
    pass
mic.terminate()
