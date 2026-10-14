"""Speed test: how fast does a 7B CadQuery model run on this Mac?

Measures, for the same prompt:
  - load time
  - time to first token (TTFT)
  - generation speed (tokens/s)
  - total time for a full CadQuery program
and derives the time a ~15-token edit would take.
"""
import sys
import time

from mlx_lm import load, stream_generate

MODEL = sys.argv[1] if len(sys.argv) > 1 else "yuvit-batra/qwen2.5-coder-7b-cadquery-mlx-4bit"
PROMPT = "A rectangular plate 40 mm by 20 mm, 5 mm thick, with two 5 mm through-holes spaced 24 mm apart."
EDIT_TOKENS = 15

t0 = time.perf_counter()
model, tokenizer = load(MODEL)
load_s = time.perf_counter() - t0

messages = [{"role": "user", "content": PROMPT}]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)


def run(max_tokens):
    start = time.perf_counter()
    ttft, text, last = None, "", None
    for resp in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens):
        if ttft is None:
            ttft = time.perf_counter() - start
        text += resp.text
        last = resp
    return time.perf_counter() - start, ttft, text, last


run(16)  # warm-up, not measured

total_s, ttft, text, last = run(512)

print(f"model            : {MODEL}")
print(f"load             : {load_s:.1f} s")
print(f"prompt tokens    : {last.prompt_tokens} ({last.prompt_tps:.0f} tok/s)")
print(f"time to 1st token: {ttft * 1000:.0f} ms")
print(f"generated        : {last.generation_tokens} tokens in {total_s:.2f} s")
print(f"generation speed : {last.generation_tps:.1f} tok/s")
print(f"peak memory      : {last.peak_memory:.1f} GB")
print(f"=> ~{EDIT_TOKENS}-token edit: ~{(ttft + EDIT_TOKENS / last.generation_tps) * 1000:.0f} ms")
print("\n--- output ---\n" + text)
