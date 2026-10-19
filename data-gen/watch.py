"""Live terminal view of a training run (reads the W&B run, so it works for any run in the project).

Usage (from the project root, in its own terminal while training runs):
  uv run python data-gen/watch.py              # latest run of the voice-cad project
  uv run python data-gen/watch.py <run_id>     # a given run, e.g. ytt9zll9
Ctrl+C to quit.
"""
import subprocess
import sys
import time

import wandb
from rich.align import Align
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

PROJECT = "voice-cad"
BLOCKS = "▁▂▃▄▅▆▇█"


def spark(values, style="", width=48):
    """Unicode sparkline of the last `width` values (high = high loss)."""
    values = values[-width:]
    if not values:
        return Text("—", style="dim")
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1
    return Text("".join(BLOCKS[int((v - lo) / span * (len(BLOCKS) - 1))] for v in values), style=style)


def swap_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(out.split("used = ")[1].split("M")[0]) if "used = " in out else 0.0


def fmt_time(s):
    s = int(max(s, 0))
    return f"{s // 60}:{s % 60:02d}"


def view(run, api):
    run = api.run(run.path_str if hasattr(run, "path_str") else "/".join(run.path))
    cfg, summ = run.config, run.summary
    total = int(cfg.get("iters") or 1)
    rows = list(run.scan_history(keys=["iteration", "train_loss"]))
    vals = list(run.scan_history(keys=["iteration", "val_loss"]))
    it = int(summ.get("iteration") or (rows[-1]["iteration"] if rows else 0))
    runtime = float(summ.get("_runtime") or 0)
    eta = runtime / it * (total - it) if it else 0
    best = min(vals, key=lambda r: r["val_loss"]) if vals else None
    state = run.state
    colour = {"running": "green", "finished": "cyan", "crashed": "red", "failed": "red"}.get(state, "yellow")

    head = Table.grid(expand=True)
    head.add_column(); head.add_column(justify="right")
    head.add_row(Text.assemble((f"{PROJECT} · ", "dim"), (run.name, "bold"), ("  " + str(cfg.get("adapter_path", "")), "dim")),
                 Text(f"● {state}", style=f"bold {colour}"))
    head.add_row(Text(f"lr {cfg.get('learning_rate')} · {cfg.get('num_layers')} couches · batch {cfg.get('batch_size')}"
                      f" · seq {cfg.get('max_seq_length')}", style="dim"), Text(run.id, style="dim"))

    prog = Table.grid(expand=True, padding=(0, 2))
    prog.add_column(ratio=1); prog.add_column(justify="right")
    prog.add_row(ProgressBar(total=total, completed=it, complete_style=colour),
                 Text(f"{it}/{total} it  {100 * it / total:4.0f}%", style="bold"))
    prog.add_row(Text(f"écoulé {fmt_time(runtime)}   reste ~{fmt_time(eta)}", style="dim"), Text(""))

    sw = swap_mb()
    stats = Table.grid(expand=True, padding=(0, 3))
    for _ in range(4):
        stats.add_column(justify="center")
    stats.add_row(*(Text(k, style="dim") for k in ("tokens/s", "it/s", "mémoire max", "swap")))
    stats.add_row(Text(f"{summ.get('tokens_per_second', 0):.0f}", style="bold"),
                  Text(f"{summ.get('iterations_per_second', 0):.2f}", style="bold"),
                  Text(f"{summ.get('peak_memory', 0):.2f} Go", style="bold"),
                  Text(f"{sw:.0f} Mo", style="bold red" if sw > 1024 else "bold"))

    curves = Table(box=None, expand=True, show_header=False, padding=(0, 1))
    curves.add_column(width=7); curves.add_column(ratio=1); curves.add_column(justify="right", width=22)
    tl = [r["train_loss"] for r in rows]
    vl = [r["val_loss"] for r in vals]
    vl_plot = vl[1:] if len(vl) > 2 else vl  # the untrained eval at it 0 would flatten the curve
    curves.add_row(Text("train", style="magenta"), spark(tl, "magenta"),
                   Text(f"{tl[-1]:.3f}" if tl else "—", style="bold magenta"))
    curves.add_row(Text("val", style="cyan"), spark(vl_plot, "cyan"),
                   Text(f"{vl[-1]:.3f}" if vl else "—", style="bold cyan"))
    rising = bool(best) and len(vl) >= 2 and vl[-1] > best["val_loss"]
    note = (Text(f"meilleure val {best['val_loss']:.3f} à l'it {int(best['iteration'])}"
                 + ("  ·  ↑ la val remonte : il apprend par cœur" if rising else ""),
                 style="yellow" if rising else "green") if best else Text(""))

    return Panel(Group(head, Text(""), prog, Text(""), Align.center(stats), Text(""),
                       Panel(Group(curves, note), title="loss", title_align="left", border_style="dim")),
                 title="[bold]entraînement[/]", subtitle="[dim]Ctrl+C pour quitter · rafraîchi toutes les 5 s[/]",
                 border_style=colour, padding=(1, 2))


def main():
    api = wandb.Api()
    path = f"{api.default_entity}/{PROJECT}"
    run = api.run(f"{path}/{sys.argv[1]}") if len(sys.argv) > 1 else api.runs(path, order="-created_at")[0]
    with Live(view(run, api), refresh_per_second=2, screen=False) as live:
        try:
            while True:
                time.sleep(5)
                live.update(view(run, api))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
