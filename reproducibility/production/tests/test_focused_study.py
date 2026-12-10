"""Focused planning and scoring safeguards on software fixtures only."""

import json

import pytest

from tools.focused_study import AUTHORS, VERSION, approved_manifest, budget, check_author_records, draw_images, review_summary, wilson_interval
from hausavision.evaluation import ANSWER_REVIEW_KEYS


def test_gate_precedes_reading_any_cohort_file(tmp_path):
    decision = tmp_path / "unsigned.json"
    decision.write_text(json.dumps({"schema_version": 1, "protocol_revision": VERSION,
                                    "approved_for_sampling": False}), encoding="utf-8")
    absent = tmp_path / "no-cohort" / "candidate_image_disjoint.jsonl"
    with pytest.raises(ValueError, match="completed reduced-v1 protocol and cohort authorization"):
        approved_manifest(absent, decision)


def test_fixed_draw_and_request_budget():
    rows = [{"image_id": f"fixture-{index // 2}", "qa_id": index} for index in range(160)]
    draw = draw_images(rows, 20, 42)
    assert draw == draw_images(list(reversed(rows)), 20, 42)
    assert len({row["image_id"] for row in draw}) == 20
    assert draw != draw_images(rows, 20, 1042)
    with pytest.raises(ValueError, match="distinct eligible images"):
        draw_images(rows, 81, 42)
    counts = budget(602)
    assert counts["inference_requests"] == 3732
    assert counts["review_records_before_consensus"] == 280
    assert counts["criterion_or_label_selections_before_consensus"] == 640
    assert budget(520, 17, 19)["inference_requests"] == 3228


def test_both_named_author_records_and_their_own_exposure_required():
    records = [{"author": author, "date": "2026-12-06", "approval_reference": "software fixture reference",
                "approved_design_and_private_cohort": True, "exposure": "software fixture disclosure"} for author in AUTHORS]
    check_author_records(records, "approved_design_and_private_cohort", require_exposure=True)
    with pytest.raises(ValueError, match="Collect separate records"):
        check_author_records(records[:1], "approved_design_and_private_cohort", require_exposure=True)
    records[1]["exposure"] = ""
    with pytest.raises(ValueError, match="actual dated author record"):
        check_author_records(records, "approved_design_and_private_cohort", require_exposure=True)


def test_missing_and_indeterminate_do_not_become_negative_ratings():
    def row(index, *, available=True, semantic=None, language=None, token_f1=0):
        return {**{key: f"{key}-{index}" for key in ANSWER_REVIEW_KEYS}, "status": "ok" if available else "error",
                "answer": "fixture" if available else "", "semantic_correct": semantic,
                "language_compliant": language, "raw_exact_match": 0, "normalized_exact_match": 0,
                "token_f1": token_f1}

    rows = [row(0, semantic=True), row(1, semantic=False, language=True, token_f1=0.25), row(2), row(3, available=False)]
    ratings = {tuple(rows[0][key] for key in ANSWER_REVIEW_KEYS): {
                   "dispositions": {"semantic": "correct", "language": "indeterminate"}},
               tuple(rows[1][key] for key in ANSWER_REVIEW_KEYS): {
                   "dispositions": {"semantic": "incorrect", "language": "compliant"}}}
    result = review_summary(rows, ratings)
    assert result["semantic_conditional_rate"] == 0.5
    assert result["semantic_eligible_range"] == [0.25, 0.75]
    assert result["language_conditional_rate"] == 1
    assert result["language_dispositions"] == {"compliant": 1, "noncompliant": 0, "indeterminate": 1, "uncertain": 0}
    assert result["review_missing_among_available"] == result["unavailable"] == 1
    assert result["lexical_outcomes_by_determinate_semantic_label"]["token_f1"]["incorrect"]["positive"] == 1
    assert wilson_interval(10, 20) == pytest.approx([0.299298, 0.700702], abs=1e-6)
    assert wilson_interval(0, 20)[1] > 0
