"""C1, part 1: audio -> FastConformer encoder frames, saved to disk for the MLX side.

The encoder lives in PyTorch/NeMo (encoder-test environment), the LLM in MLX, so the
frames are computed here and handed over as a .npy file.

Usage (from the project root):
  say -v Samantha -o audio-bridge/c1.wav --data-format=LEI16@16000 "an orange bench four meters long"
  cd encoder-test && PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python ../audio-bridge/c1_dump_frames.py ../audio-bridge/c1.wav
Writes audio-bridge/c1_frames.npy  (T, D) float32, one row per 80 ms.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import nemo.collections.asr as nemo_asr
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

MODEL = "nvidia/stt_en_fastconformer_hybrid_large_streaming_multi"
LOOKAHEAD = [70, 6]  # 480 ms, the real-time setting measured in E2

audio = Path(sys.argv[1])
model = nemo_asr.models.ASRModel.from_pretrained(MODEL, map_location="mps")
model.eval()
model.change_decoding_strategy(decoder_type="ctc")
model.encoder.set_default_att_context_size(LOOKAHEAD)

with torch.inference_mode():
    # full pass with the streaming lookahead: E2 measured it equal to the streamed frames (cos 1.0000)
    buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False)
    buf.append_audio_file(str(audio), stream_id=-1)
    signal, signal_len = buf.get_all_audios()
    enc, enc_len = model.encoder(audio_signal=signal, length=signal_len)  # (1, D, T)
    hyp = model.ctc_decoding.ctc_decoder_predictions_tensor(
        decoder_outputs=model.ctc_decoder(encoder_output=enc), decoder_lengths=enc_len, return_hypotheses=False)[0]

frames = enc[0, :, : int(enc_len[0])].T.float().cpu().numpy()  # (T, D)
out = audio.with_name(audio.stem + "_frames.npy")
np.save(out, frames)
print(f"frames {frames.shape} (T x D) = {frames.shape[0] * 80} ms of audio | mean |x| {np.abs(frames).mean():.3f}")
print(f"CTC: {hyp.text if hasattr(hyp, 'text') else hyp}")
print(f"saved: {out}")
