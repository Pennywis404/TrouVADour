"""C2, sample: read N training utterances with ElevenLabs, one voice each, and
measure what it really costs on both ElevenLabs counters.

Usage (from the project root, ELEVENLABS_API_KEY in .env):
  .venv/bin/python audio-bridge/c2_eleven_sample.py 5 [eleven_flash_v2_5|eleven_v3] [out_dir]
English voices only (labels.language == "en"), one voice per utterance.
Writes <out_dir, default audio-bridge/c2_sample>/<i>.wav (16 kHz mono) + <i>.json (text, voice, model, char timestamps).
"""
import base64
import json
import os
import random
import re
import sys
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = os.environ["ELEVENLABS_API_KEY"]


def call(path, body=None):
    headers = {"xi-api-key": KEY}
    if body:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request("https://api.elevenlabs.io" + path, headers=headers,
                                 data=json.dumps(body).encode() if body else None)
    return json.load(urllib.request.urlopen(req))


def counters():
    """(subscription counter, sum of hourly usage stats over the last 3 h)."""
    sub = call("/v1/user/subscription")["character_count"]
    now = int(time.time() * 1000)
    stats = call(f"/v1/usage/character-stats?start_unix={now - 3 * 3600 * 1000}&end_unix={now}&breakdown_type=none")
    return sub, sum(stats["usage"]["All"])


n = int(sys.argv[1])
MODEL = sys.argv[2] if len(sys.argv) > 2 else "eleven_flash_v2_5"
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "audio-bridge" / "c2_sample"
examples = [json.loads(l) for l in (ROOT / "data/examples/runs/20261018-130449/valid.jsonl").read_text().splitlines()]
random.Random(0).shuffle(examples)
texts = [re.sub(r"\s+([,.!?])", r"\1", re.sub(r"\s*‹[^›]*›\s*", " ", ex["utterance"])).strip() for ex in examples[:n]]
texts = [re.sub(r"\s+", " ", t) for t in texts]
voices = [v for v in call("/v1/voices")["voices"] if v["labels"].get("language") == "en"]
if len(voices) < n:
    sys.exit(f"only {len(voices)} English voices for {n} utterances")
random.Random(1).shuffle(voices)

OUT.mkdir(parents=True, exist_ok=True)
before = counters()
chars = 0
for i, (text, voice) in enumerate(zip(texts, voices)):
    d = call(f"/v1/text-to-speech/{voice['voice_id']}/with-timestamps?output_format=pcm_16000",
             {"text": text, "model_id": MODEL})
    pcm = base64.b64decode(d["audio_base64"])
    with wave.open(str(OUT / f"{i}.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(pcm)
    (OUT / f"{i}.json").write_text(json.dumps({"text": text, "voice": voice["name"], "model": MODEL,
                                               "alignment": d["alignment"]}, ensure_ascii=False))
    chars += len(text)
    print(f"{i}  {len(pcm) / 32000:5.2f} s  {len(text):3} chars  {voice['name'][:28]:28}  {text[:70]}")

time.sleep(30)  # both counters update with a delay
after = counters()
print(f"\n{chars} characters sent")
for name, b, a in zip(["subscription counter", "usage stats"], before, after):
    print(f"{name:21} {b:.0f} -> {a:.0f} = {a - b:.0f} credits ({(a - b) / chars:.2f} per char)")
