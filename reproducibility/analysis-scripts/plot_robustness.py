"""Plot descriptive token overlap changes from the frozen matched robustness table."""

from csv import DictReader
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("artifacts/reduced-v1-analysis/manuscript-preparation")
with (out / "paired-robustness.csv").open(newline="") as handle:
    rows = list(DictReader(handle))
assert len(rows) == 6 and {row["pairs"] for row in rows} == {"18"}
assert all(float(row["exact_gap_pp"]) == 0 for row in rows)
models = list(dict.fromkeys(row["model"] for row in rows))
entries = {(row["model"], row["variant"]): float(row["f1_gap_pp"]) for row in rows}

with plt.rc_context({"font.size":9, "svg.fonttype":"none", "pdf.fonttype":42}):
    fig, ax = plt.subplots(figsize=(7.1, 3.6), layout="constrained")
    for index, model in enumerate(models):
        for family, shift, marker, color in (("Orthographic",-0.14,"o","#24638a"),("Paraphrase",0.14,"s","#a74b24")):
            delta = entries[(model, family)]
            y = index + shift
            ax.hlines(y, delta, 0, color=color, alpha=0.55)
            ax.plot(delta, y, marker=marker, color=color, markersize=6, label=family if index==0 else None)
            ax.text(delta-0.13, y, f"{delta:.2f}".replace("-", "−"), ha="right", va="center", color=color, fontsize=8)
    ax.axvline(0, color="#3c4650", lw=0.9)
    ax.set(yticks=range(len(models)), yticklabels=models, xlim=(-5.9,0.78), xticks=(-5,-4,-3,-2,-1,0),
           xlabel="Original Hausa minus variant token F1 (percentage points)")
    ax.set_ylim(len(models)-0.38,-0.48)
    ax.grid(axis="x", alpha=0.23)
    ax.set_axisbelow(True)
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5,-0.37), frameon=False)
    fig.suptitle("Matched robustness comparisons · 18 images per variant family")
    for suffix in ("pdf","svg","png"):
        target = out / f"paired-robustness-f1.{suffix}"
        with target.open("xb") as handle:
            fig.savefig(handle, format=suffix, dpi=300)
    plt.close(fig)
