#!/usr/bin/env python3
"""Plan the focused study after approval and summarize the sealed baseline audit."""

import argparse
from collections import Counter, defaultdict
from datetime import date
import json
from math import sqrt
from pathlib import Path
import re
from statistics import mean

from hausavision.annotation_pilot import _verified_rows, write_json
from hausavision.annotations import HOOKED_LETTERS
from hausavision.config import file_digest, object_digest, read_config
from hausavision.data import manifest_paths
from hausavision.evaluation import ANSWER_REVIEW_KEYS, evaluate_predictions
from hausavision.evidence import verify_run


VERSION = "reduced-v1"
AUTHORS = ("Hassan Shaibu", "Jibrin Abdullahi Dallatu")
MODELS = ("qwen", "gemma", "internvl")
BASELINES = ("english_image", "hausa_image")
ROBUSTNESS_IMAGES = 20
AUDIT_IMAGES = 20
VARIANT_SEED = 42
AUDIT_SEED = 1042
SHA256 = re.compile(r"[0-9a-f]{64}")
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/confirmatory-reduced.toml"
ANALYSIS = ROOT / "configs/analysis-plan.toml"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def iso_date(value):
    if not isinstance(value, str):
        return False
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def check_author_records(records, flag, *, require_exposure=False):
    """Require separate, attributable records for both named authors."""
    if (not isinstance(records, list) or len(records) != len(AUTHORS)
            or not all(isinstance(row, dict) and nonempty_text(row.get("author")) for row in records)
            or {row["author"] for row in records} != set(AUTHORS)):
        raise ValueError("Collect separate records from Hassan Shaibu and Jibrin Abdullahi Dallatu")
    for row in records:
        if (row.get(flag) is not True or not iso_date(row.get("date"))
                or not nonempty_text(row.get("approval_reference"))
                or (require_exposure and not nonempty_text(row.get("exposure")))):
            raise ValueError(f"Obtain an actual dated author record from {row['author']}")


def budget(baselines, orthographic=ROBUSTNESS_IMAGES, paraphrases=ROBUSTNESS_IMAGES, audit=AUDIT_IMAGES):
    """Count scheduled requests and fully available review tasks at the given sizes."""
    if min(baselines, orthographic, paraphrases, audit) < 0 or max(orthographic, paraphrases, audit) > baselines:
        raise ValueError("Require nonnegative counts and at most one variant of each family per base QA")
    models = len(MODELS)
    answer_tasks = 2 * audit * models
    variants = orthographic + paraphrases
    return {
        "eligible_baseline_qa": baselines,
        "per_model": {"E01": baselines, "E02": baselines, "E05": orthographic, "E06": paraphrases},
        "inference_requests": models * (2 * baselines + variants),
        "variant_assignments": variants,
        "cross_author_variant_reviews": variants,
        "variant_review_criterion_responses": 4 * variants,
        "answer_audit_tasks_max": answer_tasks,
        "independent_answer_reviews_max": 2 * answer_tasks,
        "answer_semantic_and_language_labels_max": 4 * answer_tasks,
        "review_records_before_consensus": variants + 2 * answer_tasks,
        "criterion_or_label_selections_before_consensus": 4 * (variants + answer_tasks),
    }


def approved_manifest(manifest, decision_path):
    """Require a dated decision naming this exact cohort before reading its records."""
    decision = read_json(decision_path)
    authors = decision.get("authors")
    exposure = decision.get("prior_exposure")
    if (
        type(decision.get("schema_version")) is not int or decision["schema_version"] != 1
        or decision.get("approved_for_sampling") is not True or decision.get("protocol_revision") != VERSION
        or not isinstance(authors, list) or sorted(authors) != sorted(AUTHORS)
        or not isinstance(exposure, dict)
        or any(not nonempty_text(exposure.get(key)) for key in ("assessment", "near_duplicate_assessment"))
    ):
        raise ValueError("Sampling requires the completed reduced-v1 protocol and cohort authorization")
    check_author_records(decision.get("author_declarations"), "approved_design_and_private_cohort", require_exposure=True)
    if not iso_date(decision.get("decision_date")):
        raise ValueError("Use an ISO decision date (YYYY-MM-DD)")
    exclusions = exposure.get("excluded_image_ids")
    if not isinstance(exclusions, list) or any(not isinstance(key, str) or not SHA256.fullmatch(key) for key in exclusions):
        raise ValueError("Record the exact decoded image SHA-256 exclusions, or an explicit empty list")
    for key in ("manifest_sha256", "provenance_sha256"):
        if not isinstance(decision.get(key), str) or not SHA256.fullmatch(decision[key]):
            raise ValueError(f"The cohort decision must contain a valid {key}")
    provenance_path = manifest_paths(manifest.parent)["provenance"]
    if file_digest(provenance_path) != decision["provenance_sha256"]:
        raise ValueError("Preparation provenance differs from the approved cohort")
    provenance = read_json(provenance_path)
    if (provenance["manifest_sha256"]["candidate"] != decision["manifest_sha256"]
            or set(exclusions) != set(provenance["prior_development_exposure"])):
        raise ValueError("The signed cohort and exclusions differ from preparation provenance")
    if file_digest(manifest) != decision["manifest_sha256"]:
        raise ValueError("Manifest differs from the approved cohort")
    rows, manifest_sha, provenance_sha = _verified_rows(manifest)
    if manifest_sha != decision["manifest_sha256"] or provenance_sha != decision["provenance_sha256"]:
        raise ValueError("The cohort changed while being read")
    if {row["image_id"] for row in rows} & set(exclusions):
        raise ValueError("An excluded exposure image remains in the cohort")
    return [row for row in rows if row["split"] == "test"]


def draw_images(rows, count, seed):
    """Rank image IDs and independently rank the QAs within the selected images."""
    by_image = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    if len(by_image) < count:
        raise ValueError(f"Need {count} distinct eligible images, found {len(by_image)}")
    image_order = sorted(by_image, key=lambda image: object_digest([seed, "image", image]))
    return [min(by_image[image], key=lambda row: object_digest([seed, "qa", image, row["qa_id"]]))
            for image in image_order[:count]]


def variant_assignments(robustness_rows):
    assignments = []
    for row in robustness_rows:
        orthography = "hooked_letter" if any(letter in row["ques_ha"] for letter in HOOKED_LETTERS) else "orthographic"
        assignments.extend({"qa_id": row["qa_id"], "variant_type": name} for name in (orthography, "paraphrase"))
    return assignments


def prepare_samples(manifest, decision, output):
    decision_sha = file_digest(decision)
    rows = approved_manifest(manifest, decision)
    manifest_sha = read_json(decision)["manifest_sha256"]
    robustness = draw_images(rows, ROBUSTNESS_IMAGES, VARIANT_SEED)
    audit = draw_images(rows, AUDIT_IMAGES, AUDIT_SEED)
    assignments = variant_assignments(robustness)
    if file_digest(decision) != decision_sha or file_digest(manifest) != manifest_sha:
        raise ValueError("The cohort decision or manifest changed while being read")
    output.mkdir(mode=0o700, parents=True)
    variants_path = output / "variant-assignments.json"
    audit_path = output / "answer-audit-qa-ids.json"
    write_json(variants_path, assignments)
    write_json(audit_path, [row["qa_id"] for row in audit])
    write_json(output / "sampling-receipt.json", {
        "protocol_revision": VERSION,
        "sampling_decision_sha256": decision_sha,
        "manifest_sha256": manifest_sha,
        "eligible_test_images": len({row["image_id"] for row in rows}),
        "robustness_seed": VARIANT_SEED, "answer_audit_seed": AUDIT_SEED,
        "variant_assignments_sha256": file_digest(variants_path),
        "answer_audit_sha256": file_digest(audit_path),
        "variant_type_counts": dict(Counter(row["variant_type"] for row in assignments)),
        "qa_category_counts": {"robustness": dict(Counter(row["category"] for row in robustness)),
                               "answer_audit": dict(Counter(row["category"] for row in audit))},
        "shared_image_count": len({row["image_id"] for row in robustness} & {row["image_id"] for row in audit}),
        "maximum_planned_workload": budget(len(rows)),
    })
    write_json(output / "annotation-decision.UNSIGNED.json", {
        "schema_version": 1, "approved_for_annotation": False, "decision_date": "", "authors": list(AUTHORS),
        "protocol_revision": VERSION, "manifest_sha256": manifest_sha,
        "assignments_sha256": file_digest(variants_path), "prior_exposure": read_json(decision)["prior_exposure"],
    })


def final_inputs(cohort_decision, sample_dir, annotation_decision):
    """Resolve the exact workload against the authorized cohort and closed variant ledger."""
    from hausavision.experiment import make_plan

    config = read_config(CONFIG)
    receipt_path = sample_dir / "sampling-receipt.json"
    assignments_path = sample_dir / "variant-assignments.json"
    sample_path = sample_dir / "answer-audit-qa-ids.json"
    receipt, annotation = read_json(receipt_path), read_json(annotation_decision)
    cohort = read_json(cohort_decision)
    assignments_sha, audit_sha = file_digest(assignments_path), file_digest(sample_path)
    if (receipt.get("protocol_revision") != VERSION or receipt.get("sampling_decision_sha256") != file_digest(cohort_decision)
            or receipt.get("variant_assignments_sha256") != assignments_sha or receipt.get("answer_audit_sha256") != audit_sha
            or annotation.get("protocol_revision") != VERSION or annotation.get("approved_for_annotation") is not True
            or annotation.get("assignments_sha256") != assignments_sha or sorted(annotation.get("authors", [])) != sorted(AUTHORS)
            or annotation.get("prior_exposure") != cohort.get("prior_exposure")):
        raise ValueError("Approved cohort, frozen sample and author annotation decision must agree")
    rows = approved_manifest(config.file("manifest"), cohort_decision)
    if receipt["manifest_sha256"] != cohort["manifest_sha256"] or annotation["manifest_sha256"] != cohort["manifest_sha256"]:
        raise ValueError("The approved inputs must use the same frozen manifest")
    expected_variants = variant_assignments(draw_images(rows, ROBUSTNESS_IMAGES, VARIANT_SEED))
    if (read_json(assignments_path) != expected_variants
            or read_json(sample_path) != [row["qa_id"] for row in draw_images(rows, AUDIT_IMAGES, AUDIT_SEED)]):
        raise ValueError("Assignments and audit sample must match the predefined image draws")
    ledger = read_json(config.file("variants"))
    scope = ledger["scope"]
    if (scope.get("assignments_sha256") != assignments_sha
            or scope.get("annotation_decision_sha256") != file_digest(annotation_decision)
            or [{key: task[key] for key in ("qa_id", "variant_type")} for task in ledger["tasks"]] != expected_variants):
        raise ValueError("The validated variants must come from the exact authorized assignments")
    plan = make_plan(config)
    orthographic = sum(item.variant["variant_type"] in {"orthographic", "hooked_letter"} for item in plan.items if item.variant)
    paraphrases = sum(item.variant["variant_type"] == "paraphrase" for item in plan.items if item.variant)
    if not (0 < orthographic <= ROBUSTNESS_IMAGES and 0 < paraphrases <= ROBUSTNESS_IMAGES):
        raise ValueError("Both exploratory families need eligible cross-author validated variants, at most 20 each")
    hashes = {"manifest_sha256": cohort["manifest_sha256"], "dataset_provenance_sha256": cohort["provenance_sha256"],
              "cohort_decision_sha256": file_digest(cohort_decision), "variant_assignments_sha256": assignments_sha,
              "answer_audit_sha256": audit_sha, "annotation_decision_sha256": file_digest(annotation_decision),
              "variants_sha256": file_digest(config.file("variants")), "configuration_sha256": file_digest(CONFIG),
              "analysis_plan_sha256": file_digest(ANALYSIS)}
    return plan, {"schema_version": 1, "protocol_revision": VERSION, "hashes": hashes, "answer_audit_sha256": audit_sha,
                  "workload": budget(len(rows), orthographic, paraphrases)}


def approve_run(args):
    from hausavision.experiment import approve_plan

    decision = read_json(args.decision)
    if decision.get("approved_for_inference") is not True or decision.get("protocol_revision") != VERSION:
        raise ValueError("The final reduced-v1 inference record is unsigned")
    check_author_records(decision.get("author_approvals"), "approved_for_inference")
    plan, expected = final_inputs(args.cohort_decision, args.sample_dir, args.annotation_decision)
    if any(decision.get(key) != value for key, value in expected.items()):
        raise ValueError("The final author decision does not match the exact plan and closed ledger")
    pilots = ROOT / "runs/returned-pilots"
    bundle = ROOT / "artifacts/gpu-pilot-transfer/hausavision-gpu-pilot-input-v1.tar.gz"
    receipt = ROOT / "artifacts/gpu-pilot-results/qwen/hausavision-qwen-pilot-v1.tar.gz.receipt.json"
    record = approve_plan(plan, args.output, researcher="; ".join(AUTHORS), protocol_revision=VERSION,
                          analysis_plan=ANALYSIS, decision_record=args.decision,
                          pilot_runs=[pilots / "qwen-v1/qwen/predictions.jsonl",
                                      pilots / "gemma-e2b-v2-t4-01/gemma/predictions.jsonl",
                                      pilots / "internvl-v2-t4-01/internvl/predictions.jsonl"],
                          qwen_v1_bundle=bundle, qwen_v1_seal_sha256=read_json(receipt)["seal_sha256"])
    print(json.dumps({"approval_sha256": file_digest(args.output), "workload": expected["workload"],
                      "protocol_revision": record["protocol_revision"]}, indent=2))


def wilson_interval(successes, total):
    if not total:
        return None
    rate = successes / total
    z = 1.959963984540054
    scale = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / scale
    width = z * sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / scale
    return [0.0 if not successes else max(0.0, center - width),
            1.0 if successes == total else min(1.0, center + width)]


def review_summary(rows, ratings):
    eligible = len(rows)
    available = [row for row in rows if row["status"] == "ok" and row["answer"].strip()]
    reviewed = []
    language = Counter()
    uncertain = 0
    for row in available:
        rating = ratings.get(tuple(row[key] for key in ANSWER_REVIEW_KEYS))
        if rating is None:
            continue
        semantic = rating["dispositions"]["semantic"]
        language_disposition = rating["dispositions"]["language"]
        semantic_labels = {"correct": True, "incorrect": False, "uncertain": None}
        language_labels = {"compliant": True, "noncompliant": False, "uncertain": None, "indeterminate": None}
        if (semantic not in semantic_labels or language_disposition not in language_labels
                or semantic_labels[semantic] is not row["semantic_correct"]
                or language_labels[language_disposition] is not row["language_compliant"]):
            raise ValueError("Independent-review dispositions do not match the verified scoring labels")
        language[language_disposition] += 1
        if semantic == "uncertain":
            uncertain += 1
        else:
            reviewed.append(row)
    missing = len(available) - len(reviewed) - uncertain
    correct = sum(row["semantic_correct"] for row in reviewed)
    determinate_language = language["compliant"] + language["noncompliant"]
    metrics = {}
    for field in ("raw_exact_match", "normalized_exact_match", "token_f1"):
        strata = {}
        for label in (True, False):
            values = [row[field] for row in reviewed if row["semantic_correct"] is label]
            strata["correct" if label else "incorrect"] = {
                "semantic_n": len(values), "positive": sum(value > 0 for value in values),
                "zero": sum(value == 0 for value in values), "mean": mean(values) if values else None,
            }
        metrics[field] = strata
    return {
        "eligible": eligible, "available": len(available), "unavailable": eligible - len(available),
        "review_missing_among_available": missing, "semantic_determinate": len(reviewed),
        "semantic_correct": correct, "semantic_incorrect": len(reviewed) - correct, "semantic_uncertain": uncertain,
        "semantic_conditional_rate": correct / len(reviewed) if reviewed else None,
        "semantic_conditional_wilson_95": wilson_interval(correct, len(reviewed)),
        "semantic_eligible_range": [correct / eligible, (correct + uncertain + missing + eligible - len(available)) / eligible],
        "language_dispositions": {key: language[key] for key in ("compliant", "noncompliant", "indeterminate", "uncertain")},
        "language_determinate": determinate_language,
        "language_conditional_rate": language["compliant"] / determinate_language if determinate_language else None,
        "language_conditional_wilson_95": wilson_interval(language["compliant"], determinate_language),
        "lexical_outcomes_by_determinate_semantic_label": metrics,
    }


def report_audit(predictions, seals, answer_audit, decision_path, ratings_path, output, figure_dir=None):
    if __package__:
        from .review_answers import apply_two_author_ratings
    else:
        from review_answers import apply_two_author_ratings

    if len(predictions) != len(MODELS) or len(seals) != len(MODELS):
        raise ValueError("Supply each model's predictions and independently captured seal SHA-256 in matching order")
    decision = read_json(decision_path)
    input_paths = (answer_audit, decision_path, ratings_path)
    checksums = {path: file_digest(path) for path in input_paths}
    if decision.get("protocol_revision") != VERSION or decision.get("answer_audit_sha256") != checksums[answer_audit]:
        raise ValueError("Answer-audit IDs differ from the reduced-v1 author decision")
    qa_ids = read_json(answer_audit)
    if (not isinstance(qa_ids, list) or len(qa_ids) != AUDIT_IMAGES or not all(type(item) is int for item in qa_ids)
            or len(set(qa_ids)) != AUDIT_IMAGES):
        raise ValueError(f"Require exactly {AUDIT_IMAGES} distinct frozen answer-audit QA IDs")
    by_model = {}
    approval_sha = None
    rows = []
    for path, seal in zip(predictions, seals, strict=True):
        run = verify_run(path, seal_sha256=seal)
        snapshot = run.manifest["snapshot"]
        model = snapshot["model"]
        approval = snapshot.get("approval")
        if (snapshot["configuration"]["mode"] != "confirmatory" or model in by_model
                or snapshot["configuration"]["conditions"] != [*BASELINES, "hausa_variant"]
                or not approval or approval["snapshot"]["decision_record_sha256"] != checksums[decision_path]
                or (approval_sha is not None and approval["sha256"] != approval_sha)):
            raise ValueError("Audit requires three confirmatory runs under the same focused author decision")
        approval_sha = approval["sha256"]
        by_model[model] = {"run_id": run.summary["run_id"], "seal_sha256": seal}
        rows.extend(row for row in run.records if row["qa_id"] in qa_ids and row["condition"] in BASELINES)
    expected = {(model, condition, qa_id) for model in MODELS for condition in BASELINES for qa_id in qa_ids}
    if len(rows) != len(expected) or {(row["model"], row["condition"], row["qa_id"]) for row in rows} != expected:
        raise ValueError("Audit archive does not have exactly the frozen baseline review slots")
    id_images = {(row["qa_id"], row["image_id"]) for row in rows}
    if len(id_images) != AUDIT_IMAGES or len({image for _, image in id_images}) != AUDIT_IMAGES:
        raise ValueError("The answer-audit cohort must have one QA per identical image across conditions")
    scores, rating_index = apply_two_author_ratings(evaluate_predictions(rows, confirmatory=True), ratings_path,
                        approval_sha256=approval_sha, sample_sha256=checksums[answer_audit], seal_sha256s=seals)
    available_keys = {tuple(row[key] for key in ANSWER_REVIEW_KEYS) for row in scores
                      if row["status"] == "ok" and row["answer"].strip()}
    if rating_index.keys() != available_keys:
        raise ValueError("Every usable sampled answer needs a bound final or unresolved decision")
    groups = {model: {condition: review_summary([row for row in scores if row["model"] == model
                                                and row["condition"] == condition], rating_index)
                      for condition in BASELINES} for model in MODELS}
    dispositions = read_json(ratings_path)["result"]
    if any(file_digest(path) != digest for path, digest in checksums.items()):
        raise ValueError("Audit inputs changed during analysis")
    write_json(output, {"protocol_revision": VERSION, "run_evidence": by_model, "run_approval_sha256": approval_sha,
                        "input_sha256": {str(path): digest for path, digest in checksums.items()},
                        "pre_consensus_agreement": dispositions["pre_consensus_agreement"],
                        "resolution_counts": dispositions["resolution_counts"],
                        "inference_scope": "exploratory image-weighted audit with two-author consensus", "groups": groups})
    if figure_dir:
        write_audit_artifacts(figure_dir, groups)


def write_audit_artifacts(output, groups):
    """Render the audited endpoints with their determinate denominators and Wilson intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hausavision.figures import write_latex_table

    output.mkdir(mode=0o700, parents=True)
    model_names = {"qwen": "Qwen3.5-4B", "gemma": "Gemma 4 E2B IT", "internvl": "InternVL3.5-4B"}
    audit_rows = [(f"{model_names[model]} · {language}", groups[model][condition]) for model in MODELS
                  for condition, language in zip(BASELINES, ("English", "Hausa"), strict=True)]
    with plt.rc_context({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42}):
        figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
        for ax, title, prefix in zip(axes, ("Semantic correctness", "Requested-language compliance"),
                                     ("semantic", "language"), strict=True):
            for index, (_, row) in enumerate(audit_rows):
                total = row[f"{prefix}_determinate"]
                rate = row[f"{prefix}_conditional_rate"]
                if rate is not None:
                    low, high = row[f"{prefix}_conditional_wilson_95"]
                    ax.errorbar(100 * rate, index, xerr=[[100 * (rate - low)], [100 * (high - rate)]], fmt="o",
                                capsize=3, color="#286182" if index % 2 == 0 else "#A04F2C", markersize=5)
                ax.text(102, index, f"{total}/{row['eligible']}", va="center", fontsize=8)
            ax.set(title=title, xlabel="Rate among determinate judgments (%)", xlim=(-4, 115),
                   xticks=(0, 25, 50, 75, 100))
            ax.set_yticks(range(len(audit_rows)), labels=[label for label, _ in audit_rows])
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="x", alpha=0.23)
        axes[0].invert_yaxis()
        figure.suptitle("Exploratory two-author audit · Pointwise 95% Wilson intervals · Determinate / planned at right")
        for extension in ("pdf", "svg", "png"):
            figure.savefig(output / f"semantic-language-audit.{extension}", dpi=300)
        plt.close(figure)
    write_latex_table(output / "semantic-language-audit.tex", [
        {"group": label, "n": row["eligible"], "semantic": f"{row['semantic_correct']}/{row['semantic_determinate']}",
         "language": f"{row['language_dispositions']['compliant']}/{row['language_determinate']}",
         "uncertain": row["semantic_uncertain"], "indeterminate": row["language_dispositions"]["indeterminate"]}
        for label, row in audit_rows], {"group": "Model and language", "n": "Planned", "semantic": "Correct/determinate",
         "language": "Compliant/determinate", "uncertain": "Semantic uncertain", "indeterminate": "Language indeterminate"})


def main():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    count = commands.add_parser("budget", help="Count planned requests without reading any dataset files")
    count.add_argument("--baseline-qa", type=int, required=True)
    count.add_argument("--orthographic", type=int, default=ROBUSTNESS_IMAGES)
    count.add_argument("--paraphrases", type=int, default=ROBUSTNESS_IMAGES)
    sample = commands.add_parser("sample", help="Draw the two cohorts after protocol and cohort approval")
    sample.add_argument("--manifest", type=Path, required=True)
    sample.add_argument("--decision", type=Path, required=True)
    sample.add_argument("--output", type=Path, required=True)
    for name in ("inference-draft", "approve"):
        release = commands.add_parser(name, help="Prepare an unsigned exact decision or bind the two signed author approvals")
        release.add_argument("--cohort-decision", type=Path, required=True)
        release.add_argument("--sample-dir", type=Path, required=True)
        release.add_argument("--annotation-decision", type=Path, required=True)
        release.add_argument("--output", type=Path, required=True)
        if name == "approve":
            release.add_argument("--decision", type=Path, required=True)
    audit = commands.add_parser("audit", help="Summarize blinded ratings joined to the sealed answer-audit cohort")
    audit.add_argument("--predictions", type=Path, nargs=3, required=True)
    audit.add_argument("--seals", nargs=3, required=True)
    audit.add_argument("--answer-audit", type=Path, required=True)
    audit.add_argument("--decision", type=Path, required=True)
    audit.add_argument("--ratings", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--figure-dir", type=Path)
    args = root.parse_args()
    try:
        if args.command == "budget":
            print(json.dumps(budget(args.baseline_qa, args.orthographic, args.paraphrases), indent=2))
        elif args.command == "sample":
            prepare_samples(args.manifest, args.decision, args.output)
        elif args.command == "inference-draft":
            _, draft = final_inputs(args.cohort_decision, args.sample_dir, args.annotation_decision)
            write_json(args.output, draft | {"approved_for_inference": False, "author_approvals": [
                {"author": author, "date": "", "approval_reference": "", "approved_for_inference": False}
                for author in AUTHORS]})
        elif args.command == "approve":
            approve_run(args)
        else:
            report_audit(args.predictions, args.seals, args.answer_audit, args.decision, args.ratings, args.output, args.figure_dir)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        root.exit(2, f"focused_study: {exc}\n")


if __name__ == "__main__":
    main()
