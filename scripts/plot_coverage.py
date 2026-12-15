"""Plot the verified output regions of --probe96. Requires matplotlib."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

DOCS = Path(__file__).resolve().parents[1] / "docs"
with (DOCS / "probe96.csv").open(encoding="utf-8-sig") as src:
    rows = {row["case"]: row for row in csv.DictReader(line for line in src if not line.startswith("#"))}

old, isolated, fixed = (rows[key] for key in ("legacy_reused", "legacy_isolated", "tail_isolated"))
total = int(old["total"])
missing = int(isolated["nonfinite"])
assert total == 96**2 and missing == total - 64**2
assert old["verdict"] == fixed["verdict"] == "pass" and isolated["verdict"] == "fail"
assert int(fixed["nonfinite"]) == int(old["nonfinite"]) == 0

ink, muted, line = "#EAF3F8", "#ABBDCE", "#304158"
fresh, stale, empty = "#53DDC5", "#92A7CE", "#FF9B6E"
fig = plt.figure(figsize=(12, 5.7), facecolor="#0E1A2A")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(570, 0))
ax.axis("off")


def text(x, y, s, size, color=ink, align="left", bold=False):
    ax.text(x, y, s, size=size, color=color, ha=align, va="center",
            fontfamily="DejaVu Sans", fontweight="bold" if bold else "normal")


text(40, 37, "CUDA   /   GEMM     •     96 × 96 OUTPUT", 11, fresh, bold=True)
text(1160, 37, "RTX 5070 Ti Laptop GPU     /     FP32", 11, muted, "right")
text(40, 89, "How a kernel passed after writing only 44% of its output", 21, bold=True)
ax.plot([40, 1160], [130, 130], color=line)

columns = [
    ("Reused buffer", stale, f"{missing:,} stale values", "False pass"),
    ("NaN prefill", empty, f"{missing:,} missing values", "Failure detected"),
    ("Masked tail tiles", fresh, f"{total:,} fresh values", "Pass"),
]
for panel, (title, accent, count, result) in enumerate(columns):
    cx = 225 + panel * 375
    text(cx, 166, title, 14, align="center", bold=True)
    # Each square represents 8 x 8 outputs. The GPU probe checks the exact
    # 64 x 64 finite region element by element before returning success.
    for i in range(12):
        for j in range(12):
            x, y = cx - 107 + 18*j, 198 + 18*i
            color = fresh if i < 8 and j < 8 else accent
            if color == empty:
                ax.add_patch(Rectangle((x, y), 15, 15, fc="#3E2D2B", ec=empty, lw=0.6))
                ax.plot([x+4, x+11], [y+11, y+4], color=empty, lw=0.8)
            else:
                ax.add_patch(Rectangle((x, y), 15, 15, color=color, lw=0))
    text(cx, 443, count, 14, accent, "center", True)
    text(cx, 475, result, 12, muted, "center")

ax.plot([40, 1160], [507, 507], color=line)
text(40, 539, "One square = 8 × 8 outputs. Green marks values written by the register-tiled kernel.", 11, muted)
text(1160, 539, "--probe96", 11, fresh, "right", True)
fig.savefig(DOCS / "gemm_coverage.png", dpi=150)
plt.close(fig)
