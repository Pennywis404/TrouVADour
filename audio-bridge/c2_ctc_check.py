"""C2, check: does the frozen FastConformer understand the ElevenLabs audio?

For each c2_sample/<i>.wav: CTC transcript (480 ms lookahead) vs the text that was read,
word error rate, and audio length vs the end of ElevenLabs' character timestamps.

Usage: cd encoder-test && PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python ../audio-bridge/c2_ctc_check.py [sample_dir]
"""
import json
import sys
import re
import wave
from pathlib import Path

import torch
import nemo.collections.asr as nemo_asr
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

SAMPLE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "c2_sample"
model = nemo_asr.models.ASRModel.from_pretrained("nvidia/stt_en_fastconformer_hybrid_large_streaming_multi", map_location="mps")
model.eval()
model.change_decoding_strategy(decoder_type="ctc")
model.encoder.set_default_att_context_size([70, 6])

words = lambda s: re.sub(r"[^a-z' ]+", " ", s.lower()).split()


def wer(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1] / max(len(ref), 1)


total_err = total_words = 0
for wav in sorted(SAMPLE.glob("*.wav")):
    meta = json.loads(wav.with_suffix(".json").read_text())
    with wave.open(str(wav)) as w:
        seconds = w.getnframes() / w.getframerate()
    with torch.inference_mode():
        buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False)
        buf.append_audio_file(str(wav), stream_id=-1)
        signal, signal_len = buf.get_all_audios()
        enc, enc_len = model.encoder(audio_signal=signal, length=signal_len)
        hyp = model.ctc_decoding.ctc_decoder_predictions_tensor(
            decoder_outputs=model.ctc_decoder(encoder_output=enc), decoder_lengths=enc_len, return_hypotheses=False)[0]
    hyp = hyp.text if hasattr(hyp, "text") else hyp
    ref = words(meta["text"])
    e = wer(ref, words(hyp))
    total_err += e * len(ref)
    total_words += len(ref)
    end = meta["alignment"]["character_end_times_seconds"][-1]
    print(f"{wav.stem}  WER {100 * e:3.0f}%  audio {seconds:.2f} s / timestamps end {end:.2f} s  [{meta['voice'][:14]}]")
    print(f"   read: {' '.join(ref)}")
    print(f"   heard: {hyp}")
print(f"\noverall WER {100 * total_err / total_words:.0f}% over {total_words} words")
