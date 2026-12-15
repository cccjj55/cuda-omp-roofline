"""Render medians from the saved GPU run."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).parent
data = json.loads((root / "measurements.json").read_text(encoding="utf-8"))
bg, fg, sub = "#0e1829", "#f1f6ff", "#abc0d7"
plt.rcParams.update({"text.color": fg, "xtick.color": sub, "ytick.color": sub})
fig = plt.figure(figsize=(13, 4.55), facecolor=bg)
fig.text(.035, .873, "Warehouse event prediction", size=22, weight="bold")
fig.text(.96, .887, "CAUSAL DECODER    /    FP32", color="#67d4e8", weight="bold",
         size=12, ha="right")
fig.text(.036, .782, f'Synthetic sequences   /   8 input + 8 output tokens   /   {data["gpu"]}',
         size=13, color=sub)
for i, (title, key, fmt, color) in enumerate([
        ("Output tokens / s", "output_tokens_s", ".0f", "#65dfcb"),
        ("Time to first token · ms", "ttft_ms", ".2f", "#83b6ff"),
        ("Peak allocation · MiB", "peak_allocated_mib", ".3f", "#f3b771")]):
    ax = fig.add_axes([.035+i*.323, .235, .282, .375], facecolor=bg)
    values = [r[key] for r in data["batches"]]
    bars = ax.bar(range(3), values, width=.64, color=color)
    ax.set(yticks=[], ylim=(0, max(values)*1.27), xticks=range(3),
           xticklabels=["Batch 1", "Batch 2", "Batch 4"])
    ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=4, size=12)
    ax.tick_params(length=0, labelsize=11, pad=6)
    ax.set_title(title, size=14, weight="bold", pad=15)
    ax.spines[:].set_visible(False)
fig.text(.035, .059, f'{data["exact"]} / {data["test_rows"]} exact matches    •    '
         f'Constant baseline {data["baseline_exact"]} / {data["test_rows"]}    •    '
         f'{data["repeats"]} timed batches per size    •    Offline greedy decode',
         color=sub, size=12)
fig.savefig(root / "batch.png", dpi=145)
plt.close(fig)
