"""Render the approved baseline hits on a zero-based percentage axis."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MODELS = {
    "Qwen3.5-4B": "Qwen",
    "Gemma 4 E2B IT": "Gemma",
    "InternVL3.5-4B Instruct": "InternVL",
}
COLORS = ("#246582", "#a14d24")

with (ROOT / "data" / "baseline-lexical.csv").open(newline="") as handle:
    records = {(r["model"], r["language"]): r for r in csv.DictReader(handle)}
assert len(records) == 6
assert {r["n"] for r in records.values()} == {"602"}

with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
    fig, ax = plt.subplots(figsize=(3.27, 2.02))
    width = .33
    for offset, (language, color) in enumerate(zip(("English", "Hausa"), COLORS, strict=True)):
        values = [100 * int(records[(model, language)]["normalized_em_hits"]) /
                  int(records[(model, language)]["n"]) for model in MODELS]
        centers = [i + (offset-.5) * width for i in range(len(MODELS))]
        bars = ax.bar(centers, values, width=width, label=language, color=color)
        ax.bar_label(bars, [f"{v:.2f}" for v in values], padding=1.5, fontsize=7, color=color)
    ax.set_xticks(range(len(MODELS)), MODELS.values())
    ax.set_ylabel("Operational NEM (%)")
    ax.set_ylim(0, 5)
    ax.set_yticks(range(6))
    ax.set_title("English and Hausa baselines", fontsize=9, loc="left")
    ax.legend(loc="upper left", fontsize=7, ncols=2, frameon=False)
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=.4)
    fig.savefig(ROOT / "figures" / "english_hausa_percent.pdf")
    plt.close(fig)
