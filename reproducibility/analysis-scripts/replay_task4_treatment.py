"""Replay the approved reduced-v1 Task 4 treatment from audited, immutable inputs."""

from pathlib import Path

from hausavision.config import file_digest
from hausavision.evaluation import ANSWER_REVIEW_KEYS, evaluate_predictions
from hausavision.evidence import json_document, publish_once, verify_run
from tools.focused_study import BASELINES, MODELS, review_summary, write_audit_artifacts
from tools.review_answers import TWO_AUTHORS, apply_two_author_ratings, read_json

RESULTS = Path("artifacts/reduced-v1-analysis")
BUNDLE = Path("data/private-independent-review/reduced-v1")
RELEASE = BUNDLE / "final-author-approval-2026-12-08" / "analysis-release-approval.json"
AS_SUBMITTED = RESULTS / "as-submitted-audit.json"
RATINGS = BUNDLE / "two-author-ratings.json"
SAMPLE = Path("runs/approved/reduced-sample/answer-audit-qa-ids.json")
DECISION = Path("runs/approved/reduced-inference-decision.json")
PRODUCTION = Path("runs/returned-exploratory/reduced-01")


def summarize(scores, ratings):
    return {
        model: {
            condition: review_summary(
                [row for row in scores if row["model"] == model and row["condition"] == condition],
                ratings,
            )
            for condition in BASELINES
        }
        for model in MODELS
    }


def main():
    release = read_json(RELEASE)
    as_submitted = read_json(AS_SUBMITTED)
    treatment = release["task_4_treatment"]
    assert release["approval_conditions_satisfied"] and release["joint_option"] == "A"
    assert set(release["author_approvals"]) == set(TWO_AUTHORS)
    for author, record in release["author_approvals"].items():
        attestation = Path(record["dated_attestation"])
        signoff = Path(record["consensus_signoff"])
        assert file_digest(attestation) == record["dated_attestation_sha256"]
        assert file_digest(signoff) == record["consensus_signoff_sha256"]
        decision = read_json(attestation)
        assert decision["author_id"] == author and decision["option"] == "A"
        assert decision["authorizes_final_analysis_and_unblinding"] and decision["approves_exact_consensus"]
        assert decision["consensus_sha256"] == release["consensus_sha256"]
    assert file_digest(Path(treatment["disclosure_path"])) == treatment["disclosure_sha256"]
    assert (treatment["original_first_pass_card"], treatment["dimension"]) == (4, "language")
    assert (treatment["primary"], treatment["as_submitted_sensitivity"]) == ("uncertain", "compliant")
    assert all(file_digest(Path(path)) == digest for path, digest in as_submitted["input_sha256"].items())
    assert read_json(DECISION)["answer_audit_sha256"] == file_digest(SAMPLE)
    sample = set(read_json(SAMPLE))
    seals = [as_submitted["run_evidence"][model]["seal_sha256"] for model in MODELS]
    selected = []
    for model, seal in zip(MODELS, seals, strict=True):
        run = verify_run(PRODUCTION / model / "predictions.jsonl", seal_sha256=seal)
        assert run.manifest["snapshot"]["approval"]["sha256"] == as_submitted["run_approval_sha256"]
        selected.extend(row for row in run.records if row["qa_id"] in sample and row["condition"] in BASELINES)
    expected = {(model, condition, qa_id) for model in MODELS for condition in BASELINES for qa_id in sample}
    assert len(selected) == len(expected) == 120 and len({row["image_id"] for row in selected}) == 20
    assert {(row["model"], row["condition"], row["qa_id"]) for row in selected} == expected
    scores, ratings = apply_two_author_ratings(
        evaluate_predictions(selected, confirmatory=True), RATINGS,
        approval_sha256=as_submitted["run_approval_sha256"], sample_sha256=file_digest(SAMPLE), seal_sha256s=seals,
    )
    assert set(ratings) == {tuple(row[key] for key in ANSWER_REVIEW_KEYS) for row in scores}
    assert summarize(scores, ratings) == as_submitted["groups"]
    (target,) = tuple(key for key, rating in ratings.items() if rating["task_id"] == treatment["blinded_task_id"])
    original = ratings[target]
    assert original["dispositions"]["language"] == "compliant" and original["language_compliant"] is True
    assert original["resolution"] == "first_pass_agreement" and original["reason_code"] is None
    amended_scores = [
        row | {"language_compliant": None} if tuple(row[key] for key in ANSWER_REVIEW_KEYS) == target else row
        for row in scores
    ]
    amended_ratings = ratings | {target: original | {
        "dispositions": original["dispositions"] | {"language": "uncertain"}, "language_compliant": None,
    }}
    groups = summarize(amended_scores, amended_ratings)
    previous = as_submitted["groups"]
    changed_groups = [(m, c) for m in MODELS for c in BASELINES if previous[m][c] != groups[m][c]]
    model, condition, _ = target
    assert changed_groups == [(model, condition)]
    old, new = previous[model][condition], groups[model][condition]
    changed_fields = {key for key in new if new[key] != old[key]}
    assert changed_fields <= {"language_dispositions", "language_determinate", "language_conditional_rate", "language_conditional_wilson_95"}
    assert new["language_determinate"] == old["language_determinate"] - 1
    assert new["language_dispositions"] == old["language_dispositions"] | {
        "compliant": old["language_dispositions"]["compliant"] - 1,
        "uncertain": old["language_dispositions"]["uncertain"] + 1,
    }

    input_hashes = {str(path): file_digest(path) for path in (RELEASE, AS_SUBMITTED, RATINGS, Path(__file__))}
    provenance = {"option": "A", "original_first_pass_card": 4, "dimension": "language",
                  "primary": "uncertain", "sensitivity": "as submitted (compliant)", "input_sha256": input_hashes}
    publish_once(RESULTS / "primary-audit.json", json_document(as_submitted | {
        "groups": groups, "language_provenance_treatment": provenance,
    }))
    language_fields = ("language_dispositions", "language_determinate", "language_conditional_rate", "language_conditional_wilson_95")
    publish_once(RESULTS / "task4-language-sensitivity.json", json_document(provenance | {
        "affected_group": {"model": model, "condition": condition, "eligible": new["eligible"]},
        "primary": {field: new[field] for field in language_fields},
        "as_submitted_sensitivity": {field: old[field] for field in language_fields},
        "first_pass_agreement_and_semantic_and_lexical_summaries_preserved": True,
    }))
    write_audit_artifacts(RESULTS / "audit-figures", groups)


if __name__ == "__main__":
    main()
