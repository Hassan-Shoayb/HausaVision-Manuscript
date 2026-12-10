"""Build aggregate post-hoc tables and the punctuation figure from audited CSVs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "manuscript-draft-v1" / "technical-audit"
PREPARATION = HERE.parent / "manuscript-preparation"
NAMES = {"qwen": "Qwen3.5-4B", "gemma": "Gemma 4 E2B IT", "internvl": "InternVL3.5-4B Instruct"}
LANGUAGES = ("English", "Hausa")
METRICS = ("em", "nem", "token_f1")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def save_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(headers)
        writer.writerows(rows)


def save_tex_rows(path, rows):
    path.write_text("".join(" & ".join(row) + r" \\" + "\n" for row in rows), encoding="utf-8")


def scores_for(row, rule):
    return tuple(f"{float(row[f'{rule}_{metric}_pct']):.2f}" for metric in METRICS)


def build():
    source = read_rows(AUDIT / "PUNCTUATION_SENSITIVITY_ANALYSIS.csv")
    baseline = {(r["model"], r["language"]): r for r in read_rows(PREPARATION / "baseline-lexical.csv")}
    assert len(source) == len(baseline) == 6
    for r in source:
        v = baseline[NAMES[r["model"]], r["language"]]
        assert r["eligible"] == v["n"]
        assert r["primary_em_hits"] == v["raw_em_hits"]
        assert r["primary_nem_hits"] == v["normalized_em_hits"]
        assert f"{float(r['primary_token_f1_pct']):.2f}" == v["token_f1"]
    rows = [
        (NAMES[r["model"]], r["language"], r["eligible"], *scores_for(r, "primary"),
         *scores_for(r, "posthoc_terminal"), *scores_for(r, "posthoc_unicode_p"))
        for r in source
    ]
    save_csv(HERE / "tables" / "punctuation-sensitivity.csv",
             ("model", "language", "requests", *(f"{rule}_{metric}_pct"
                for rule in ("primary", "posthoc_terminal", "posthoc_unicode_p") for metric in METRICS)), rows)
    save_tex_rows(HERE / "tables" / "terminal-punctuation-rows.tex",
                  [(r[0], r[1], " / ".join(r[3:6]), " / ".join(r[6:9])) for r in rows])
    save_tex_rows(HERE / "tables" / "unicode-punctuation-rows.tex",
                  [(r[0], r[1], *r[9:12]) for r in rows])

    cases = read_rows(AUDIT / "SEMANTIC_MISMATCH_ANALYSIS.csv")
    matched = read_rows(PREPARATION / "automatic-vs-semantic.csv")
    assert len(cases) == len({r["prediction_id"] for r in cases}) == 58
    assert len(cases) == sum(int(r["n"]) for r in matched if r["human_label"] == "correct")
    assert all(r["signed_semantic_disposition"] == "correct" for r in cases)
    assert all(r["primary_em"] == r["primary_nem"] for r in cases)
    assert all(r["posthoc_terminal_nem"] == r["posthoc_unicode_p_nem"] for r in cases)

    def outcomes(rows):
        primary = sum(r["primary_em"] == "1" for r in rows)
        terminal = sum(r["primary_em"] == "0" and r["posthoc_terminal_nem"] == "1" for r in rows)
        remaining = sum(r["primary_em"] == "0" and r["posthoc_terminal_nem"] == "0" for r in rows)
        assert primary + terminal + remaining == len(rows)
        return primary, terminal, remaining

    categories = (
        "Primary strict exact match",
        "Additional NEM match after terminal stripping",
        "Unexplained mismatch after both punctuation rules",
    )
    assert outcomes(cases) == (4, 13, 41)
    outcome_rows = [
        (label, *(str(results[i]) for results in
                  [*(outcomes([r for r in cases if r["language"] == l]) for l in LANGUAGES), outcomes(cases)]))
        for i, label in enumerate(categories)
    ]
    save_csv(HERE / "tables" / "semantic-audit-match-outcomes.csv", ("scoring_outcome", *LANGUAGES, "Total"), outcome_rows)
    save_tex_rows(HERE / "tables" / "semantic-audit-match-outcomes-rows.tex", outcome_rows)
    plot(source)


def plot(source):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=.19, right=.98, bottom=.26, top=.87, wspace=.12)
    for ax, language in zip(axes, LANGUAGES, strict=True):
        for y, row in enumerate(r for r in source if r["language"] == language):
            primary = float(row["primary_nem_pct"])
            stripped = float(row["posthoc_terminal_nem_pct"])
            ax.plot([primary, stripped], [y, y], lw=2.4, color="#a6b9c6", zorder=2)
            ax.scatter(stripped, y, s=62, marker="o", color="#007785", zorder=3,
                       label="Post-hoc terminal stripped" if y == 0 else None, clip_on=False)
            ax.scatter(primary, y, s=45, marker="D", facecolor="white", edgecolor="#213746",
                       linewidth=1.2, zorder=4, label="Frozen primary" if y == 0 else None, clip_on=False)
        ax.set_title(language, fontweight="bold", loc="left", pad=9)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_xlim(-.9, 41.6)
        ax.grid(axis="x", color="#d7e0e6")
        ax.set_axisbelow(True)
        ax.set_ylim(2.55, -.55)
        ax.tick_params(axis="both", length=0)
        for position in ("top", "right", "left"):
            ax.spines[position].set_visible(False)
        ax.spines["bottom"].set_color("#bac8d0")
    axes[0].set_yticks([0, 1, 2], ("Qwen3.5-4B", "Gemma 4 E2B IT", "InternVL3.5-4B"))
    fig.supxlabel("Normalized exact match (%)", y=.12, x=.59, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.59, -.018), fontsize=9, handletextpad=.35)
    for extension in ("pdf", "png", "svg"):
        fig.savefig(HERE / "figures" / f"posthoc-punctuation-nem.{extension}", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    build()
