"""C2: read every unique utterance with ElevenLabs v3, rotating over the English voices.

One file per utterance, named by a hash of its text, so the audio can be joined to the
train / valid / test splits later without depending on any order. Resumable: an utterance
whose .json exists is skipped. Stops by itself once BUDGET credits have been used by this run.

Usage (from the project root, ELEVENLABS_API_KEY in .env):
  .venv/bin/python audio-bridge/c2_generate.py --limit 50     # first 50 (in a fixed random order)
  .venv/bin/python audio-bridge/c2_generate.py --workers 4    # everything left, 4 requests at a time
Writes data/audio/eleven_v3/<key>.wav  16 kHz mono, + 1 s of silence at the end (the encoder needs
                                       ~480 ms of audio after the last word, see c2_ctc_check)
       data/audio/eleven_v3/<key>.json text, voice, model, seconds, ElevenLabs character timestamps
"""
import argparse
import base64
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "audio" / "eleven_v3"
MODEL = "eleven_v3"
BUDGET = 80_000  # credits this run may use
PAD_SECONDS = 1.0
KEY = os.environ["ELEVENLABS_API_KEY"]


def call(path, body=None, tries=5):
    headers = {"xi-api-key": KEY}
    if body:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request("https://api.elevenlabs.io" + path, headers=headers,
                                 data=json.dumps(body).encode() if body else None)
    for attempt in range(tries):
        try:
            return json.load(urllib.request.urlopen(req, timeout=120))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(2 ** attempt * 5)
                continue
            raise SystemExit(f"HTTP {e.code} on {path}: {e.read().decode()[:300]}")
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt * 5)


def spoken(utterance):
    """The sentence as said: markers removed, no space before punctuation, single spaces."""
    text = re.sub(r"\s*‹[^›]*›\s*", " ", utterance)
    return re.sub(r"\s+", " ", re.sub(r"\s+([,.!?])", r"\1", text)).strip()


def key(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--workers", type=int, default=1, help="parallel requests (Creator plan allows 5)")
args = ap.parse_args()

texts = sorted({spoken(json.loads(l)["utterance"])
                for p in sorted((ROOT / "data/examples/runs").glob("*/valid.jsonl"))
                for l in p.read_text().splitlines() if l.strip()})
random.Random(0).shuffle(texts)
voices = sorted((v for v in call("/v1/voices")["voices"] if v["labels"].get("language") == "en"),
                key=lambda v: v["voice_id"])
random.Random(0).shuffle(voices)
todo = [(i, t) for i, t in enumerate(texts) if not (OUT / f"{key(t)}.json").exists()]
todo = todo[: args.limit] if args.limit else todo
print(f"{len(texts)} utterances, {len(texts) - len([1 for i, t in enumerate(texts) if not (OUT / f'{key(t)}.json').exists()])} done, "
      f"{len(todo)} to do now | {len(voices)} English voices | {sum(len(t) for _, t in todo)} characters")

OUT.mkdir(parents=True, exist_ok=True)
start = call("/v1/user/subscription")["character_count"]
t0 = time.time()


def generate(item):
    i, text = item
    voice = voices[i % len(voices)]  # rotation over the fixed order: each voice gets ~1/25 of everything
    d = call(f"/v1/text-to-speech/{voice['voice_id']}/with-timestamps?output_format=pcm_16000",
             {"text": text, "model_id": MODEL})
    pcm = base64.b64decode(d["audio_base64"])
    k = key(text)
    with wave.open(str(OUT / f"{k}.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(pcm + b"\x00\x00" * int(16000 * PAD_SECONDS))
    (OUT / f"{k}.json").write_text(json.dumps({  # written last: its presence means "done"
        "text": text, "voice": voice["name"], "voice_id": voice["voice_id"], "model": MODEL,
        "seconds_speech": len(pcm) / 32000, "pad_seconds": PAD_SECONDS, "alignment": d["alignment"]},
        ensure_ascii=False))


# Creator plan: 5 concurrent requests for non-Flash models (elevenlabs.io/docs/models); 429s are retried.
with ThreadPoolExecutor(args.workers) as pool:
    for n, _ in enumerate(pool.map(generate, todo), 1):
        if n % 25 == 0 or n == len(todo):
            used = call("/v1/user/subscription")["character_count"] - start
            rate = (time.time() - t0) / n
            print(f"{n}/{len(todo)}  {rate:.1f} s/utterance  ~{used} credits so far (counter may lag)"
                  f"  eta {rate * (len(todo) - n) / 60:.0f} min", flush=True)
            if used > BUDGET:
                pool.shutdown(cancel_futures=True)
                raise SystemExit(f"stopped: {used} credits used > budget {BUDGET}")

time.sleep(30)  # the counter updates with a delay
used = call("/v1/user/subscription")["character_count"] - start
chars = sum(len(t) for _, t in todo)
print(f"\ndone {len(todo)} utterances in {(time.time() - t0) / 60:.1f} min | {chars} characters | "
      f"{used} credits ({used / max(chars, 1):.2f}/char)")
