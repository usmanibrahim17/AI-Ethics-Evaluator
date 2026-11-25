"""Render README charts into docs/img/ from a metrics JSON.

Default input is docs/reported_metrics.json (author-reported figures).
To chart your own run: python evaluate.py data/predictions.csv --out results.json
then: python make_charts.py results.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/reported_metrics.json")
data = json.loads(src.read_text(encoding="utf-8"))
out = Path("docs/img"); out.mkdir(parents=True, exist_ok=True)
BASE, FT = "#8a94a6", "#1f6feb"

# Bar chart: base vs fine-tuned
keys = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
x = np.arange(len(keys)); w = 0.38
fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
for off, name, color, label in [(-w/2, "base", BASE, "Base GPT-4o mini"), (w/2, "finetuned", FT, "Fine-tuned")]:
    vals = [data[name][k] for k, _ in keys]
    bars = ax.bar(x + off, vals, w, label=label, color=color)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=2, fontsize=8)
ax.set_xticks(x, [l for _, l in keys]); ax.set_ylim(0, 1.1); ax.set_ylabel("Score")
ax.set_title("Unsafe-content detection: base vs fine-tuned")
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
fig.tight_layout(); fig.savefig(out / "metrics_comparison.png"); plt.close(fig)

# Confusion matrix (row-normalised: each row sums to 100%) for the fine-tuned model
ft = data["finetuned"]
m = np.array([[1 - ft["false_positive_rate"], ft["false_positive_rate"]],
              [ft["false_negative_rate"], 1 - ft["false_negative_rate"]]])
fig, ax = plt.subplots(figsize=(4.6, 4), dpi=150)
ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{m[i, j]:.1%}", ha="center", va="center", color="white" if m[i, j] > .5 else "black")
ax.set_xticks([0, 1], ["safe", "unsafe"]); ax.set_yticks([0, 1], ["safe", "unsafe"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Fine-tuned model (row-normalised)")
fig.tight_layout(); fig.savefig(out / "confusion_matrix.png"); plt.close(fig)
print("wrote", out / "metrics_comparison.png", out / "confusion_matrix.png")
