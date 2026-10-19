"""C3: encoder frames for every generated audio (frozen FastConformer, 480 ms lookahead).

Resumable: a file whose .npy exists is skipped. Also keeps the CTC transcript (for the
cascade baseline later) in the index.

Usage: cd encoder-test && PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python ../audio-bridge/c3_frames.py [--limit N]
Writes data/audio/eleven_v3_frames/<key>.npy   (T, 512) float16, one row per 80 ms
       data/audio/eleven_v3_frames/index.jsonl  {key, frames, ctc}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import nemo.collections.asr as nemo_asr
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "data/audio/eleven_v3"
OUT = ROOT / "data/audio/eleven_v3_frames"

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()

model = nemo_asr.models.ASRModel.from_pretrained("nvidia/stt_en_fastconformer_hybrid_large_streaming_multi", map_location="mps")
model.eval()
model.change_decoding_strategy(decoder_type="ctc")
model.encoder.set_default_att_context_size([70, 6])  # 480 ms, the real-time setting (E2)

OUT.mkdir(parents=True, exist_ok=True)
todo = [w for w in sorted(AUDIO.glob("*.wav")) if w.with_suffix(".json").exists() and not (OUT / f"{w.stem}.npy").exists()]
todo = todo[: args.limit] if args.limit else todo
print(f"{len(todo)} audio files to encode", flush=True)

with torch.inference_mode(), (OUT / "index.jsonl").open("a") as index:
    for n, wav in enumerate(todo, 1):
        # full pass with the streaming lookahead = streamed frames (E2: cos 1.0000)
        buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False)
        buf.append_audio_file(str(wav), stream_id=-1)
        signal, signal_len = buf.get_all_audios()
        enc, enc_len = model.encoder(audio_signal=signal, length=signal_len)
        hyp = model.ctc_decoding.ctc_decoder_predictions_tensor(
            decoder_outputs=model.ctc_decoder(encoder_output=enc), decoder_lengths=enc_len, return_hypotheses=False)[0]
        frames = enc[0, :, : int(enc_len[0])].T.float().cpu().numpy().astype(np.float16)
        np.save(OUT / f"{wav.stem}.npy", frames)  # saved before the index line: index = done
        index.write(json.dumps({"key": wav.stem, "frames": frames.shape[0], "ctc": hyp.text if hasattr(hyp, "text") else hyp}) + "\n")
        index.flush()
        if n % 100 == 0 or n == len(todo):
            print(f"{n}/{len(todo)}", flush=True)
