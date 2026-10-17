"""Run a (fine-tuned) model word by word: feed a word, get the edits it emits.

Same text format as make_streaming.py: the model sees the scene, then one line
per word "| <word> -> <edits or <wait>>", and completes the current line.
Used by evaluate.py and by the live viewer server.
"""
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"


class StreamModel:
    def __init__(self, model=BASE_MODEL, adapter=None):
        self.model, self.tokenizer = load(model, adapter_path=adapter)
        self.sampler = make_sampler(temp=0.0)  # greedy: same input, same edits
        self.text = ""

    def reset(self, scene_lines):
        self.text = "<scene>\n" + "".join(f"{line}\n" for line in scene_lines) + "</scene>\n"
        self.format_failures = 0  # answers that never reached a newline (counted as <wait>)

    def feed(self, word):
        """Append one heard word; return the edit lines emitted after it ([] = wait)."""
        self.text += f"| {word} ->"
        out = ""
        # The whole prompt is re-read at every word: simple, fast enough at this size (no KV-cache reuse yet).
        # 128 tokens covers the longest training line (113 tokens).
        for r in stream_generate(self.model, self.tokenizer, self.text, max_tokens=128, sampler=self.sampler):
            out += r.text
            if "\n" in out:
                break
        if "\n" in out:
            line = out.split("\n")[0].strip()
            edits = [] if line in ("", "<wait>") else [e.strip() for e in line.split(" ; ") if e.strip()]
        else:  # runaway answer: drop it so it does not poison the next words
            self.format_failures += 1
            edits = []
        # Store the line exactly as in training ("| word -> edits"): the streamed text loses the
        # space after "->", and a drifted context makes the next answers drift too.
        self.text += f" {' ; '.join(edits) if edits else '<wait>'}\n"
        return edits
