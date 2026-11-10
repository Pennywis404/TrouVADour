"""Stream mic (or a real-time WAV replay) through acoustic features to the audio model.

CTC supplies word-end boundaries and trace labels only. The model receives
FastConformer frames, never transcript text or dataset/gold alignments.

  cd encoder-test && PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python ../audio-bridge/live_mic.py [file.wav]
  --trace-jsonl PATH saves input/chunk/CTC/request/result events without raw audio/vectors.
"""
import argparse
import base64
import copy
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import urllib.request
import urllib.error

import numpy as np
import torch
import nemo.collections.asr as nemo_asr
from omegaconf import OmegaConf

from live_boundaries import plan_segments, plan_audio_tail
from boundary_calibration import load_policy

MODEL = "nvidia/stt_en_fastconformer_hybrid_large_streaming_multi"
DEVICE, RIGHT, SR = "mps", 6, 16000
READ_MS = 40
SAFE_FRAMES = 4  # centered STFT's most recent frames can still change
PAUSE_S = 0.8
ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="?", help="replay this WAV progressively, at its original pace")
    parser.add_argument("--server", default="http://127.0.0.1:8765")
    parser.add_argument("--trace-jsonl", "--events-jsonl", dest="trace_jsonl", type=Path)
    parser.add_argument("--boundary-policy", type=Path, help="frozen TRAIN/VALID-calibrated timing policy; no reference timestamps at runtime")
    parser.add_argument("--frames-npy", type=Path, help="optional local encoder-feature capture for cached/online parity diagnostics")
    parser.add_argument("--flush-audio-tail", action="store_true", help="experimental causal adapter: decode actual remaining frames once at EOF or capture stop")
    args = parser.parse_args()
    policy = load_policy(args.boundary_policy) if args.boundary_policy else None
    source = "wav" if args.wav else "microphone"
    trace_path = args.trace_jsonl or ROOT / "data/runs/live" / f"client-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    trace_file = trace_path.open("a", buffering=1)

    def trace(event, **fields):
        trace_file.write(json.dumps({"event": event, "timestamp": datetime.now(timezone.utc).isoformat(),
                                    "elapsed_s": round(time.monotonic() - started, 6), "source": source, **fields}) + "\n")

    def post(path, body):
        request = urllib.request.Request(args.server.rstrip("/") + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            message = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Model server rejected the stream (HTTP {error.code}): {message}") from error

    model = nemo_asr.models.ASRModel.from_pretrained(MODEL, map_location=DEVICE)
    model.eval()
    decoding = copy.deepcopy(model.cfg.aux_ctc.decoding)
    OmegaConf.set_struct(decoding, False)
    decoding.compute_timestamps = True
    decoding.ctc_timestamp_type = "word"
    model.change_decoding_strategy(decoding, decoder_type="ctc")
    attention = next(a for a in model.encoder.att_context_size_all if a[1] == RIGHT)
    model.encoder.set_default_att_context_size(attention)
    model.encoder.setup_streaming_params()
    cfg = model.encoder.streaming_cfg
    preprocessing = copy.deepcopy(model._cfg.preprocessor)
    OmegaConf.set_struct(preprocessing, False)
    preprocessing.dither, preprocessing.pad_to = 0.0, 0
    # The cached checkpoint uses NA, also used by offline c3_frames.py.
    # Prefix CMVN would change cached features; never silently claim parity.
    if str(preprocessing.normalize).lower() not in ("na", "none"):
        raise RuntimeError(f"Streaming needs a causal normalization policy; checkpoint uses {preprocessing.normalize!r}")
    pre = model.from_config_dict(preprocessing).eval()
    frame_s = float(preprocessing.window_stride) * int(model.encoder.subsampling_factor)
    if abs(frame_s - 0.08) > 1e-6:
        raise RuntimeError(f"Expected 80 ms encoder frames, got {frame_s}")

    def first_or_rest(value, first):
        return value[0 if first else 1] if isinstance(value, (list, tuple)) or OmegaConf.is_list(value) else value

    sampling_frames = model.encoder.pre_encode.get_sampling_frames()
    audio = np.zeros(0, dtype=np.float32)
    frames = []
    idx = sent_frames = sent_words = 0
    c_ch, c_t, c_len = model.encoder.get_initial_cache_state(batch_size=1)
    last_change_s, last_text, words = 0.0, "", []
    emitted_labels = []

    def encode(feats, ready, *, final=False):
        nonlocal idx, c_ch, c_t, c_len
        changed = False
        while idx < ready:
            first = idx == 0
            chunk = int(first_or_rest(cfg.chunk_size, first))
            remaining = ready - idx
            if remaining < chunk and not final:
                break
            if remaining < int(first_or_rest(sampling_frames, first)):
                if final:
                    trace("encoder.tail_skipped", input_frames=remaining, captured_s=len(audio) / SR)
                break
            cache_n = int(first_or_rest(cfg.pre_encode_cache_size, first))
            x = feats[:, :, idx:idx + min(chunk, remaining)]
            ctx = feats[:, :, max(0, idx - cache_n):idx]
            x = torch.cat([torch.zeros(1, x.size(1), cache_n - ctx.size(-1)), ctx, x], dim=-1).to(DEVICE)
            last_chunk = final and idx + int(first_or_rest(cfg.shift_size, first)) >= ready
            t0 = time.monotonic()
            enc, enc_len, c_ch, c_t, c_len = model.encoder.cache_aware_stream_step(
                processed_signal=x, processed_signal_length=torch.tensor([x.size(-1)], device=DEVICE),
                cache_last_channel=c_ch, cache_last_time=c_t, cache_last_channel_len=c_len,
                keep_all_outputs=last_chunk, drop_extra_pre_encoded=0 if first else cfg.drop_extra_pre_encoded)
            frames.append(enc[:, :, :int(enc_len[0])])
            trace("encoder.chunk", input_frame_start=idx, input_frames=x.size(-1), output_frames=int(enc_len[0]),
                  available_frames=sum(f.size(-1) for f in frames), captured_s=len(audio) / SR,
                  final=last_chunk, encode_s=round(time.monotonic() - t0, 6))
            idx += int(first_or_rest(cfg.shift_size, first))
            changed = True
        return changed

    def ctc_words():
        all_frames = torch.cat(frames, dim=-1)
        hypothesis = model.ctc_decoding.ctc_decoder_predictions_tensor(
            decoder_outputs=model.ctc_decoder(encoder_output=all_frames),
            decoder_lengths=torch.tensor([all_frames.size(-1)], device=DEVICE), return_hypotheses=True)[0]
        timestamps = getattr(hypothesis, "timestamp", None)
        if not isinstance(timestamps, dict) or "word" not in timestamps:
            raise RuntimeError("NeMo returned no CTC word offsets; refusing untimed acoustic segmentation")
        return timestamps["word"]

    def send_ready(*, final=False):
        nonlocal sent_frames, sent_words
        if not frames:
            return
        all_frames = torch.cat(frames, dim=-1)[0].T.float().cpu().numpy().astype(np.float16)
        for segment in plan_segments(words, sent_words, sent_frames, len(all_frames), final=final, frame_s=frame_s, policy=policy):
            new = all_frames[segment.frame_start:segment.frame_end]
            metadata = {"session_id": session_id, "source": source, "audio_end_s": segment.audio_end_s, "captured_s": len(audio) / SR,
                        "frame_start": segment.frame_start, "frame_end": segment.frame_end, "word_index": segment.index}
            metadata["raw_ctc_end_s"] = (float(words[segment.index]["end_offset"]) + 1) * frame_s
            trace("model.request", word=segment.word, n=len(new), **metadata)
            t0 = time.monotonic()
            result = post("/api/frames", {"frames": base64.b64encode(new.tobytes()).decode(), "n": len(new),
                                          "word": segment.word, **metadata})
            trace("model.result", word=segment.word, post_s=round(time.monotonic() - t0, 6), result=result, **metadata)
            sent_frames, sent_words = segment.frame_end, segment.index + 1
            emitted_labels.append(segment.word)
            print(f"{segment.word:>12} -> {' ; '.join(result['edits']) or '<wait>'}   ({result['seconds']} s; audio {segment.audio_end_s:.2f}s)", flush=True)

    def update_words():
        nonlocal words, last_text, last_change_s
        words = ctc_words()
        labels = [str(w["word"]) for w in words]
        text = " ".join(labels)
        if text != last_text:
            trace("ctc.hypothesis", words=[{"word": str(w["word"]), "start_offset": int(w["start_offset"]),
                                          "end_offset": int(w["end_offset"])} for w in words], captured_s=len(audio) / SR)
            if labels[:len(emitted_labels)] != emitted_labels:
                trace("ctc.revised_committed", emitted=emitted_labels, hypothesis=labels, captured_s=len(audio) / SR)
                raise RuntimeError("CTC revised an already emitted word boundary. Stop, reset the scene and restart the stream; no suffix was silently reassigned.")
            last_text, last_change_s = text, len(audio) / SR

    with urllib.request.urlopen(args.server.rstrip("/") + "/api/health", timeout=15) as response:
        session_id = json.load(response).get("session_id")
    if not session_id:
        raise RuntimeError("No active audio-model session. Connect the viewer before starting this client.")
    input_spec = ["-re", "-i", args.wav] if args.wav else ["-f", "avfoundation", "-i", ":0"]
    mic = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", *input_spec, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], stdout=subprocess.PIPE)
    trace("source.start", file=str(Path(args.wav).resolve()) if args.wav else None, model=MODEL,
          session_id=session_id, normalize=str(preprocessing.normalize), lookahead_s=RIGHT * frame_s, frame_s=frame_s,
          boundary_policy={"candidate": policy.candidate, "sha256": hashlib.sha256(args.boundary_policy.read_bytes()).hexdigest()}
          if policy else {"candidate": "raw"})
    print(f"lookahead {RIGHT * 80} ms | {source} | trace {trace_path}\n", flush=True)
    reason = "eof"
    try:
        with torch.inference_mode():
            try:
                while True:
                    raw = mic.stdout.read(SR * READ_MS // 1000 * 2)
                    if not raw:
                        break
                    audio = np.concatenate([audio, np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768])
                    sig = torch.from_numpy(audio)[None]
                    feats, flen = pre(input_signal=sig, length=torch.tensor([sig.size(1)]))
                    if encode(feats, max(0, int(flen[0]) - SAFE_FRAMES)):
                        update_words()
                        send_ready()
                    # Input time, not inference wait time, decides an audio pause.
                    if words and len(audio) / SR - last_change_s > PAUSE_S:
                        send_ready(final=True)
            except KeyboardInterrupt:
                reason = "interrupted"
            if len(audio):
                sig = torch.from_numpy(audio)[None]
                feats, flen = pre(input_signal=sig, length=torch.tensor([sig.size(1)]))
                if encode(feats, int(flen[0]), final=True):
                    update_words()
                send_ready(final=True)
                if args.flush_audio_tail and frames:
                    all_frames = torch.cat(frames, dim=-1)[0].T.float().cpu().numpy().astype(np.float16)
                    tail = plan_audio_tail(sent_frames, len(all_frames))
                    if tail:
                        first, end = tail
                        new = all_frames[first:end]
                        metadata = {"session_id": session_id, "source": source,
                                    "audio_end_s": min(len(audio) / SR, end * frame_s),
                                    "captured_s": len(audio) / SR, "frame_start": first,
                                    "frame_end": end, "word_index": sent_words, "is_audio_tail": True}
                        trace("model.request", word="", n=len(new), **metadata)
                        t0 = time.monotonic()
                        result = post("/api/frames", {"frames": base64.b64encode(new.tobytes()).decode(),
                                                     "n": len(new), "word": "", **metadata})
                        trace("model.result", word="", post_s=round(time.monotonic() - t0, 6), result=result, **metadata)
                        sent_frames = end
                        print(f"  audio tail -> {' ; '.join(result['edits']) or '<wait>'}   ({result['seconds']} s)", flush=True)
            trace("source.end", reason=reason, captured_s=len(audio) / SR, sent_words=sent_words, sent_frames=sent_frames)
    except BaseException as error:
        trace("source.error", error=type(error).__name__, message=str(error), captured_s=len(audio) / SR)
        raise
    finally:
        mic.terminate()
        mic.wait(timeout=5)
        if args.frames_npy and frames:
            args.frames_npy.parent.mkdir(parents=True, exist_ok=True)
            captured_frames = torch.cat(frames, dim=-1)[0].T.float().cpu().numpy().astype(np.float16)
            with args.frames_npy.open("wb") as output:
                np.save(output, captured_frames, allow_pickle=False)
            trace("encoder.features_saved", file=str(args.frames_npy.resolve()), shape=list(captured_frames.shape),
                  sha256=hashlib.sha256(args.frames_npy.read_bytes()).hexdigest())
        trace_file.close()


if __name__ == "__main__":
    main()
