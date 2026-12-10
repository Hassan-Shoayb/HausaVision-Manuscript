"""Build manuscript tables and a matched comparison figure from verified reduced-v1 analysis."""

import csv
from pathlib import Path
from statistics import mean

from hausavision.config import file_digest
from hausavision.evaluation import VARIANT_TYPES, evaluate_predictions, write_csv
from hausavision.evidence import json_document, publish_once, verify_run
from hausavision.figures import write_latex_table
from tools.focused_study import BASELINES, MODELS
from tools.review_answers import read_json

ROOT = Path("artifacts/reduced-v1-analysis")
OUT = ROOT / "manuscript-preparation"
NAMES = {"qwen": "Qwen3.5-4B", "gemma": "Gemma 4 E2B IT", "internvl": "InternVL3.5-4B Instruct"}
LANG = dict(zip(BASELINES, ("English", "Hausa"), strict=True))


def table(name, rows, columns):
    write_csv(OUT / f"{name}.csv", rows, columns=columns)
    write_latex_table(OUT / f"{name}.tex", rows, columns)


def interval_text(bounds, scale=100):
    return f"{scale*bounds[0]:.1f} to {scale*bounds[1]:.1f}" if bounds else "Unavailable"


def main():
    audit = read_json(ROOT / "primary-audit.json")
    assert audit["language_provenance_treatment"]["option"] == "A"
    lexical = ROOT / "lexical"
    contrasts = {(row["model"], row["comparison"]): row for row in read_json(lexical / "analysis.json")}
    with (lexical / "condition_scores.csv").open(newline="") as handle:
        conditions = {(row["model"], row["condition"]): row for row in csv.DictReader(handle)}
    assert len(audit["groups"]) == len(MODELS) and len(contrasts) == 9
    OUT.mkdir(mode=0o700)
    baseline, robustness, human, comparison = [], [], [], []
    for model in MODELS:
        prediction_path = Path("runs/returned-exploratory/reduced-01") / model / "predictions.jsonl"
        run = verify_run(prediction_path, seal_sha256=audit["run_evidence"][model]["seal_sha256"])
        scored = evaluate_predictions(run.records, confirmatory=True)
        baseline_hausa = {row["qa_id"]: row for row in scored if row["condition"] == "hausa_image"}
        for condition in BASELINES:
            auto = conditions[(model, condition)]
            expected = int(auto["eligible"])
            exact_hits = round(float(auto["normalized_exact_match"]) * expected)
            raw_hits = round(float(auto["raw_exact_match"]) * expected)
            assert exact_hits == raw_hits and expected == 602 and int(auto["failed"]) == 0
            baseline.append(dict(model=NAMES[model], language=LANG[condition], n=expected, raw_em_hits=raw_hits,
                                 normalized_em_hits=exact_hits, token_f1=f"{100*float(auto['token_f1']):.2f}"))
            row = audit["groups"][model][condition]
            val = row["language_dispositions"]
            human.append(dict(model=NAMES[model], language=LANG[condition], planned=row["eligible"],
                              semantic=f"{row['semantic_correct']}/{row['semantic_determinate']}",
                              semantic_ci=interval_text(row["semantic_conditional_wilson_95"]),
                              semantic_uncertain=row["semantic_uncertain"],
                              compliance=f"{val['compliant']}/{row['language_determinate']}",
                              language_ci=interval_text(row["language_conditional_wilson_95"]),
                              indeterminate=val["indeterminate"], language_uncertain=val["uncertain"]))
            strata = row["lexical_outcomes_by_determinate_semantic_label"]
            for label, outcome in strata["normalized_exact_match"].items():
                raw = strata["raw_exact_match"][label]
                f1 = strata["token_f1"][label]
                assert raw == outcome and f1["semantic_n"] == outcome["semantic_n"]
                comparison.append(dict(model=NAMES[model], language=LANG[condition], human_label=label,
                    n=outcome["semantic_n"], raw_exact_matches=raw["positive"], normalized_exact_matches=outcome["positive"],
                    positive_f1=f1["positive"], zero_f1=f1["zero"],
                    mean_f1_pct=None if f1["mean"] is None else round(100*f1["mean"],4)))
        for family, contrast_name in (("orthographic", "RQ2 Orthography"), ("paraphrase", "RQ3 Paraphrase")):
            variants = [row for row in scored if row["condition"] == "hausa_variant" and VARIANT_TYPES[row["variant_type"]] == family]
            matched = [(baseline_hausa[row["qa_id"]], row) for row in variants]
            assert len({base["image_id"] for base, _ in matched}) == len(matched) == 18
            assert all(base["image_id"] == variant["image_id"] and base["reference"] == variant["reference"] for base, variant in matched)
            contrast = contrasts[(model, contrast_name)]
            assert contrast["estimate"] == 0 and contrast["lower_95"] is None and contrast["p_value"] is None
            robustness.append(dict(model=NAMES[model], variant=family.capitalize(), pairs=len(matched),
                baseline_hits=sum(base["normalized_exact_match"] for base, _ in matched),
                variant_hits=sum(variant["normalized_exact_match"] for _, variant in matched),
                exact_gap_pp=f"{100*contrast['estimate']:.2f}",
                f1_gap_pp=f"{100*mean(base['token_f1']-variant['token_f1'] for base,variant in matched):.2f}",
                answer_agreement=f"{round(18*contrast['normalized_answer_agreement'])}/18"))

    table("baseline-lexical", baseline, dict(model="Model", language="Language", n="QA pairs", raw_em_hits="Raw EM hits",
          normalized_em_hits="Normalized EM hits", token_f1="Mean token F1 (%)"))
    table("paired-english-hausa", [
        dict(model=NAMES[model], pairs=entry["eligible_base_qas"], effective_images=f"{entry['effective_image_groups']:.1f}",
             gap=f"{100*entry['estimate']:.2f}", lower=f"{100*entry['lower_95']:.2f}", upper=f"{100*entry['upper_95']:.2f}")
        for model in MODELS for entry in (contrasts[(model, "RQ1 English–Hausa")],)
    ], dict(model="Model", pairs="QA pairs", effective_images="Effective image groups", gap="English minus Hausa (pp)",
            lower="95% lower (pp)", upper="95% upper (pp)"))
    table("paired-robustness", robustness, dict(model="Model",variant="Variant",pairs="Pairs",baseline_hits="Original NEM hits",
          variant_hits="Variant NEM hits",exact_gap_pp="NEM gap (pp)",f1_gap_pp="F1 gap (pp)",answer_agreement="Same normalized answer"))
    table("primary-human-audit", human, dict(model="Model",language="Language",planned="Planned",semantic="Correct / determinate",
          semantic_ci="Semantic 95% CI (%)",semantic_uncertain="Semantic uncertain",compliance="Compliant / determinate",
          language_ci="Language 95% CI (%)",indeterminate="Language indeterminate",language_uncertain="Language uncertain"))
    table("automatic-vs-semantic", comparison, dict(model="Model",language="Language",human_label="Semantic label",n="Answers",
          raw_exact_matches="Raw EM hits",normalized_exact_matches="Normalized EM hits",positive_f1="Positive token F1",
          zero_f1="Zero token F1",mean_f1_pct="Mean token F1 (%)"))
    totals = {
        label: {field: sum(row[field] for row in comparison if row["human_label"] == label)
                for field in ("n", "raw_exact_matches", "normalized_exact_matches", "positive_f1", "zero_f1")}
        for label in ("correct", "incorrect")
    }
    publish_once(OUT / "matched-metric-totals.json", json_document(totals))
    plot_comparison(comparison)
    for name in ("english_hausa", "confidence_intervals"):
        for suffix in ("pdf", "svg", "png"):
            src = lexical / f"{name}.{suffix}"
            publish_once(OUT / src.name, src.read_bytes())
    for name in ("semantic-language-audit.pdf", "semantic-language-audit.svg", "semantic-language-audit.png"):
        publish_once(OUT / name, (ROOT / "audit-figures" / name).read_bytes())
    sources = (ROOT / "primary-audit.json", lexical / "analysis.json", lexical / "condition_scores.csv")
    publish_once(OUT / "generated-artifacts.json", json_document({
        "source_sha256": {str(path): file_digest(path) for path in sources},
        "files_sha256": {path.name: file_digest(path) for path in sorted(OUT.iterdir()) if path.is_file()},
    }))


def plot_comparison(rows):
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt

    groups = [(NAMES[m], LANG[c]) for m in MODELS for c in BASELINES]
    with plt.rc_context({"font.size":9, "svg.fonttype":"none", "pdf.fonttype":42}):
        fig, ax = plt.subplots(figsize=(7.6, 4.25), layout="constrained")
        for i, (model, language) in enumerate(groups):
            correct, incorrect = (row for row in rows if (row["model"], row["language"]) == (model, language))
            assert (correct["human_label"], incorrect["human_label"]) == ("correct", "incorrect")
            n = correct["n"] + incorrect["n"]
            em = correct["normalized_exact_matches"] + incorrect["normalized_exact_matches"]
            for y, hits, color, label in ((i-0.15, correct["n"], "#24638a", "Semantic correctness"),
                                          (i+0.15, em, "#a74b24", "Normalized exact match")):
                rate = 100 * hits / n
                ax.barh(y, rate, height=0.24, color=color, label=label if i == 0 else None)
                ax.text(rate+1.6, y, f"{hits}/{n}", va="center", color=color, fontsize=8)
        ax.set(yticks=range(len(groups)), yticklabels=[f"{model} · {language}" for model,language in groups],
               xlim=(0,109), xticks=(0,25,50,75,100), xlabel="Percent of answers with a determinate semantic judgment")
        ax.invert_yaxis()
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.23)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", frameon=False)
        fig.suptitle("Human semantic judgments and exact match on the same answers")
        for suffix in ("pdf","svg","png"):
            fig.savefig(OUT / f"automatic-vs-semantic.{suffix}", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
