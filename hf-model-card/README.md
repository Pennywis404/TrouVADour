---
base_model: mlx-community/Qwen3-4B-Instruct-2507-4bit
library_name: mlx
pipeline_tag: text-generation
license: apache-2.0
language:
- en
tags:
- mlx
- lora
- streaming
- simultaneous
- 3d
- threejs
- text-to-3d
datasets:
- linagora/MinecraftStructuredDialogueCorpus
---

# Trouvadour: streaming text-to-3D scene (Qwen3-4B LoRA)

Trouvadour builds a **3D scene while you are still describing it**, word by word.
After every word it decides whether to wait or to act:

| Output | Meaning |
|---|---|
| `<wait>` | not sure yet, keep listening |
| `+ edit` | create or change an object (shown as a "ghost") |
| `revise` | fix an earlier guess ("four meters, no, three") |
| `commit` | the object is certain and becomes solid |

> **Status: finished.** v0.1 is the final release. The project is closed and
> no further versions are planned.

## Example

```
| a -> <wait>
| row -> <wait>
| of -> <wait>
| five -> <wait>
| no -> <wait>
| seven -> <wait>
| fence -> <wait>
| posts -> + post: box w=0.15 h=1 d=0.15 finish=wood ; + posts: repeat of=post n=7 dir=right spacing=1
| then -> <wait>
| take -> <wait>
| out -> <wait>
| every -> <wait>
| second -> <wait>
| one -> posts.n=4 ; posts.spacing=2 ; commit post, posts
```

It waits through "five, no, seven", builds at "posts", then applies
"take out every second one" and commits.

## Usage (MLX, Apple Silicon)

```python
from huggingface_hub import snapshot_download
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

adapter = snapshot_download("tollier/speech-to-3d-scene-qwen3-4b-lora", revision="v0.1")
model, tok = load("mlx-community/Qwen3-4B-Instruct-2507-4bit", adapter_path=adapter)
sampler = make_sampler(temp=0.0)

text = "<scene>\n</scene>\n"
for word in "an orange bench four meters long".split():
    text += f"| {word} ->"
    out = ""
    for r in stream_generate(model, tok, text, max_tokens=128, sampler=sampler):
        out += r.text
        if "\n" in out:
            break
    line = out.split("\n")[0].strip()
    print(word, "->", line)
    text += f" {line}\n"
```

```
an -> <wait>
orange -> <wait>
bench -> + bench1: box w=1.5 h=0.5 d=0.5 color=orange
four -> <wait>
meters -> <wait>
long -> bench1.w=4 ; commit bench1
```

## Training

- **Data:** 1,897 synthetic streaming sequences (+ 50 validation). Seeds come
  from real building instructions in the
  [Minecraft Structured Dialogue Corpus](https://huggingface.co/datasets/linagora/MinecraftStructuredDialogueCorpus) (CC0),
  rewritten by Claude Opus into spoken-style descriptions with timed edits, then
  checked by a validator.
- **LoRA:** rank 8, scale 20, dropout 0, last 16 layers.
- **Run:** `mlx_lm.lora`, batch 4, lr 1e-4, max length 512, checkpoint at step 850.

## Results

150 held-out examples, fed word by word, greedy decoding.

| Metric | Score |
|---|---|
| Edit recall (values ignored) | 57 % |
| Edit precision (values ignored) | 51 % |
| Edit recall (exact text) | 31 % |
| Examples fully correct | 7 % |
| Valid output | 89 % |

"Values ignored" means the right action on the right object counts, even if a
size or color is wrong.

## Limitations

- Text input only (clean transcribed words). No audio.
- Sizes and positions are often wrong; only 7 % of examples are fully right.
- Latency, flicker and comparison with an offline baseline were not measured.
- Synthetic English data; the construction language is specific to this project.

## Model details

- **Author:** Théo Ollier ([tollier](https://huggingface.co/tollier))
- **Base model:** [mlx-community/Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit)
- **Output:** a small construction language (boxes, cylinders, spheres, repeats), rendered with three.js
- **License:** Apache-2.0

## Citation

```bibtex
@misc{ollier2026trouvadour,
  title  = {Trouvadour: streaming text-to-3D scene (Qwen3-4B LoRA)},
  author = {Ollier, Théo},
  year   = {2026},
  url    = {https://huggingface.co/tollier/speech-to-3d-scene-qwen3-4b-lora}
}
```
