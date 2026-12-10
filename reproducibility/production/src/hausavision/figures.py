"""Publication figures and manuscript tables built only from supplied research records."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean

from .evaluation import Row, summarize_scores, write_csv

_TEX = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}", "–": "--", "—": "---",
}
COLORS = ("#246582", "#a14d24", "#477956", "#704f8a", "#656858")


def _tex_cell(value: object) -> str:
    if value is None:
        return "--"
    if isinstance(value, float):
        return f"{value:.3f}"
    return "".join(_TEX.get(character, character) for character in str(value))


def write_latex_table(path: str | Path, rows: Iterable[Row], columns: dict[str, str]) -> Path:
    """Write an ACL-compatible tabular fragment with escaped user/model identifiers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row_end = r" \\"
    contents = [
        r"\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + "}",
        r"\hline",
        " & ".join(_tex_cell(label) for label in columns.values()) + row_end,
        r"\hline",
    ]
    contents.extend(" & ".join(_tex_cell(row.get(key)) for key in columns) + row_end for row in rows)
    contents.extend((r"\hline", r"\end{tabular}", ""))
    path.write_text("\n".join(contents), encoding="utf-8")
    return path


def _bar(ax, rows: list[tuple[str, float]], label: str) -> None:
    keys, values = zip(*rows)
    positions = range(len(rows))
    ax.barh(positions, values, color=COLORS[0])
    ax.set_yticks(list(positions), labels=keys)
    ax.invert_yaxis()
    ax.set_xlabel(label)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)


def _comparison_plot(ax, summary: list[Row]) -> None:
    models = sorted({row["model"] for row in summary})
    conditions = sorted({row["condition"] for row in summary})
    width = 0.8 / len(conditions)
    values = {(row["model"], row["condition"]): row["operational_exact_match"] for row in summary}
    for j, condition in enumerate(conditions):
        available = [(i, values[model, condition]) for i, model in enumerate(models) if (model, condition) in values]
        ax.bar(
            [i + (j - (len(conditions) - 1) / 2) * width for i, _ in available],
            [value for _, value in available], width=width, label=condition.replace("_", " "),
            color=COLORS[j % len(COLORS)], hatch=("", "//", "\\\\")[j // len(COLORS) % 3],
        )
    ax.set_xticks(range(len(models)), labels=models, rotation=20, ha="right")
    ax.set_ylabel("Operational normalized exact match")
    ax.set_ylim(0, 1)
    ax.legend(loc="best", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def _base_weighted(rows: Iterable[Row]) -> float:
    values = defaultdict(list)
    for row in rows:
        values[row["qa_id"]].append(row["operational_difference"])
    return mean(mean(items) for items in values.values())


def _heatmap(ax, figure, pairs: list[Row]) -> None:
    variants = sorted({row["variant_type"] for row in pairs})
    models = sorted({row["model"] for row in pairs})
    groups = defaultdict(list)
    for row in pairs:
        groups[row["model"], row["variant_type"]].append(row)
    values = [
        [100 * _base_weighted(groups[model, variant]) if groups[model, variant] else float("nan") for variant in variants]
        for model in models
    ]
    scale = max(1.0, *(abs(value) for row in values for value in row if value == value))
    colored = ax.imshow(values, aspect="auto", cmap="RdBu_r", vmin=-scale, vmax=scale)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:+.1f}" if value == value else "—", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > scale * 0.65 else "black")
    ax.set_xticks(range(len(variants)), labels=variants, rotation=20, ha="right")
    ax.set_yticks(range(len(models)), labels=models)
    cbar = figure.colorbar(colored, ax=ax)
    cbar.set_label("Operational drop (pp)")


def _language_heatmap(ax, figure, rows: list[Row]) -> None:
    conditions = (
        ("english_image", "English → English"), ("english_question_hausa_answer", "English → Hausa"),
        ("hausa_question_english_answer", "Hausa → English"), ("hausa_image", "Hausa → Hausa"),
    )
    models = sorted({row["model"] for row in rows})
    cells = {(row["model"], row["condition"]): row for row in rows}
    values = [[cells.get((model, condition), {}).get("operational_exact_match", float("nan"))
               for condition, _ in conditions] for model in models]
    heatmap = ax.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    for i, model in enumerate(models):
        for j, (condition, _) in enumerate(conditions):
            row = cells.get((model, condition))
            value = values[i][j]
            ax.text(j, i, f"{value:.1%}\nn={row['eligible']}" if row else "—", ha="center", va="center",
                    color="white" if value > 0.65 else "black", fontsize=8)
    ax.set_xticks(range(len(conditions)), labels=[label for _, label in conditions], rotation=20, ha="right")
    ax.set_yticks(range(len(models)), labels=models)
    figure.colorbar(heatmap, ax=ax, label="Operational normalized exact match")


def generate_publication_artifacts(
    output_dir: str | Path, scores: Iterable[Row], *, analyses: Iterable[Row] = (),
    pairs: Iterable[Row] = (), error_rows: Iterable[Row] = (), dataset_rows: Iterable[Row] = (),
) -> list[Path]:
    """Write CSV/TeX tables and available figures, skipping figures without observations."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Publication export requires a new or empty directory: {output_dir}")
    scores, analyses, pairs = list(scores), list(analyses), list(pairs)
    summary = summarize_scores(scores)
    summary_fields = {
        "model": "Model", "condition": "Condition", "eligible": "Eligible", "image_groups": "Image groups",
        "successful": "Succeeded", "failed": "Failed", "failed_rate": "Failure rate",
        "operational_exact_match": "Operational EM", "raw_exact_match": "Raw EM (available)",
        "normalized_exact_match": "Normalized EM (available)", "token_f1": "Token F1 (available)",
    }
    analysis_fields = {
        "model": "Model", "comparison": "Contrast", "eligible_base_qas": "Base QAs",
        "primary_outcome": "Outcome", "eligible_image_groups": "Image groups", "complete_lexical_pairs": "Complete lexical pairs",
        "estimate": "Estimate", "lower_95": "CI lower", "upper_95": "CI upper",
        "p_value_holm": "Adjusted p",
    }
    produced = []
    human_rows = [row for row in summary if row["semantic_rated"] or row["language_rated"]]
    human_fields = {
        "model": "Model", "condition": "Condition", "eligible": "Eligible", "semantic_rated": "Meaning rated",
        "semantic_correct": "Meaning correct", "language_rated": "Language rated", "language_compliant": "Language compliant",
    }
    tables = [
        ("condition_scores", summary, summary_fields),
        ("paired_analysis", analyses, analysis_fields),
    ]
    if human_rows:
        tables.append(("human_evaluation", human_rows, human_fields))
    for name, records, fields in tables:
        produced.append(write_csv(output_dir / f"{name}.csv", records, columns=fields))
        produced.append(write_latex_table(output_dir / f"{name}.tex", records, fields))
    error_counts = Counter(
        (row["model"], label) for row in error_rows for label in row.get("human_error_labels") or ()
    )
    error_table = [
        {"model": model, "human_confirmed_error": label, "count": count}
        for (model, label), count in sorted(error_counts.items())
    ]
    produced.append(write_csv(output_dir / "human_error_counts.csv", error_table,
                              columns=("model", "human_confirmed_error", "count")))
    dataset_counts = Counter(row.get("split", row.get("source_split", "unspecified")) for row in dataset_rows)
    dataset_table = [{"split": split, "count": count} for split, count in sorted(dataset_counts.items(), key=lambda x: str(x[0]))]
    produced.append(write_csv(output_dir / "dataset_counts.csv", dataset_table, columns=("split", "count")))

    english_hausa = [row for row in summary if row["condition"] in {"english_image", "hausa_image"}]
    language_diagnostics = [row for row in summary if row["condition"] in {
        "english_image", "hausa_image", "hausa_question_english_answer", "english_question_hausa_answer",
    }]
    gap = [
        (row["model"], 100 * row["estimate"]) for row in analyses
        if row["baseline"] == "english_image" and row["challenger"] == "hausa_image" and row["estimate"] is not None
    ]
    variants = [row for row in pairs if row.get("variant_type")]
    severity_groups = defaultdict(list)
    for row in variants:
        if row.get("severity") is not None:
            subtype = row.get("variant_subtype") or row["variant_type"]
            severity_groups[row["model"], subtype, str(row["severity"])].append(row)
    severity = [
        (" / ".join(group), 100 * _base_weighted(group_rows))
        for group, group_rows in sorted(severity_groups.items())
    ]
    intervals = [row for row in analyses if row["lower_95"] is not None and row["upper_95"] is not None]
    if not any((summary, english_hausa, gap, variants, severity, intervals, error_table, dataset_table)):
        return produced

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    def save(name: str, title: str, draw, *, labels: int = 1) -> None:
        figure = Figure(figsize=(7, max(3.25, 1.5 + 0.30 * labels)), layout="constrained")
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        draw(ax, figure)
        ax.set_title(title, fontsize=12, loc="left")
        for suffix in ("pdf", "svg", "png"):
            path = output_dir / f"{name}.{suffix}"
            figure.savefig(path, dpi=300)
            produced.append(path)
        figure.clear()

    if summary:
        save("model_comparison", "Model performance by condition", lambda ax, fig: _comparison_plot(ax, summary))
    if english_hausa:
        save("english_hausa", "English and Hausa baselines", lambda ax, fig: _comparison_plot(ax, english_hausa))
    if any(row["condition"] in {"hausa_question_english_answer", "english_question_hausa_answer"}
           for row in language_diagnostics):
        save("cross_lingual_diagnostics", "Input and requested-answer language diagnostics",
             lambda ax, fig: _language_heatmap(ax, fig, language_diagnostics), labels=len({row["model"] for row in language_diagnostics}))
    if gap:
        save("cross_lingual_gap", "Paired English–Hausa difference",
             lambda ax, fig: _bar(ax, gap, "English − Hausa (percentage points)"), labels=len(gap))
    if variants:
        save("robustness_heatmap", "Sensitivity to validated or exploratory variants",
             lambda ax, fig: _heatmap(ax, fig, variants), labels=len({row["model"] for row in variants}))
    if severity:
        save("perturbation_severity", "Sensitivity by recorded severity",
             lambda ax, fig: _bar(ax, severity, "Original − variant (percentage points)"), labels=len(severity))
    def draw_intervals(ax, entries, *, semantic):
        positions = range(len(entries))
        for i, row in enumerate(entries):
            ax.hlines(i, 100 * row["lower_95"], 100 * row["upper_95"], color=COLORS[0])
            ax.plot(100 * row["estimate"], i, "o", color=COLORS[0])
        ax.set_yticks(list(positions), labels=[f'{row["model"]} / {row["comparison"]}' for row in entries])
        ax.invert_yaxis()
        if not semantic:
            ax.axvline(0, color="#555555", linewidth=0.8)
        ax.set_xlabel("Non-equivalence (%)" if semantic else "Baseline − comparator (percentage points)")

    differences = [row for row in intervals if row.get("primary_outcome") != "semantic_non_equivalence"]
    semantic = [row for row in intervals if row.get("primary_outcome") == "semantic_non_equivalence"]
    if differences:
        save("confidence_intervals", "Image-clustered 95% pointwise intervals",
             lambda ax, fig: draw_intervals(ax, differences, semantic=False), labels=len(differences))
    if semantic:
        save("semantic_intervals", "Human-rated paraphrase non-equivalence",
             lambda ax, fig: draw_intervals(ax, semantic, semantic=True), labels=len(semantic))
    if error_table:
        labels = [(f'{row["model"]} / {row["human_confirmed_error"]}', row["count"]) for row in error_table]
        save("error_distribution", "Human-confirmed error labels",
             lambda ax, fig: _bar(ax, labels, "Reviewed label count"), labels=len(labels))
    if dataset_table:
        labels = [(str(row["split"]), row["count"]) for row in dataset_table]
        save("dataset_distribution", "Dataset records by split",
             lambda ax, fig: _bar(ax, labels, "Number of records"), labels=len(labels))
    return produced
