"""Send a finished c4_hear.py run (its log.txt + config.json) to W&B, after the fact.

Usage (from the project root): .venv/bin/python audio-bridge/log_to_wandb.py adapters/projector-hear
Creates a run named after the folder in the W&B project "voice-cad" (same keys as watch.py reads).
"""
import json
import re
import sys
from pathlib import Path

import wandb

run_dir = Path(sys.argv[1])
cfg = json.loads((run_dir / "config.json").read_text())
run = wandb.init(project="voice-cad", name=run_dir.name, job_type="projector-hear", dir=str(run_dir),
                 config={**cfg, "iters": cfg["steps"], "learning_rate": cfg["lr"], "batch_size": cfg["batch"],
                         "adapter_path": str(run_dir), "backfilled_from": "log.txt"})
step = 0
for line in (run_dir / "log.txt").read_text().splitlines():
    if m := re.match(r"step 0 \(random projector\): valid loss ([\d.]+) \| WER (\d+)%", line):
        wandb.log({"iteration": 0, "val_loss": float(m[1]), "wer": int(m[2]) / 100}, step=0)
    elif m := re.match(r"step (\d+)/(\d+)\s+train loss ([\d.]+)", line):
        step, total = int(m[1]), int(m[2])
        wandb.log({"iteration": step, "train_loss": float(m[3])}, step=step)
    elif m := re.match(r"\s+valid loss ([\d.]+) \| WER (\d+)% on (\d+)", line):
        at = cfg["steps"] if int(m[3]) > 10 else step  # the final eval (more examples) runs at the last step
        wandb.log({"iteration": at, "val_loss": float(m[1]), "wer": int(m[2]) / 100, "wer_n": int(m[3])}, step=at)
run.summary["final_valid_wer"] = cfg["final_valid_wer"]
run.summary["best_valid_loss"] = cfg["best_valid_loss"]
print(run.url)
run.finish()
