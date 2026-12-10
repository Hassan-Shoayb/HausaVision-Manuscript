"""Single-reference lexical scores, human ratings, and paired evaluation."""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import mean
from typing import Any

from .config import object_digest

Row = dict[str, Any]
SCORE_FIELDS = (
    "raw_exact_match", "normalized_exact_match", "token_f1",
    "character_similarity", "operational_exact_match",
)
VARIANT_TYPES = {
    "orthography": "orthographic", "orthographic": "orthographic", "hooked_letter": "orthographic",
    "paraphrasing": "paraphrase", "paraphrase": "paraphrase",
}
ANSWER_REVIEW_KEYS = ("model", "condition", "sample_id")
PAIR_REVIEW_KEYS = ("model", "baseline_condition", "challenger_condition", "baseline_sample_id", "challenger_sample_id")
REVIEW_ROUTES = {
    "answer": (*ANSWER_REVIEW_KEYS, "answer_sha256"),
    "pair": (*PAIR_REVIEW_KEYS, "baseline_answer_sha256", "challenger_answer_sha256", "answer_a_origin"),
}
REVIEW_LABELS = {
    "answer": ("semantic_correct", "language_compliant", "error_labels"),
    "pair": ("semantic_equivalent",),
}
REVIEW_STATUSES = {
    "answer": ("accepted", "adjudicated"),
    "pair": ("accepted", "adjudicated", "uninterpretable", "unresolved"),
}
REVIEW_DISPLAY_FIELDS = {
    "answer": ("image_id", "question", "requested_language", "answer"),
    "pair": ("image_id", "question_a", "question_b", "answer_a", "answer_b"),
}
REVIEW_BINDING_FIELDS = ("review_bundle_sha256", "review_task_sha256", "review_public_sha256")
REVIEW_BUNDLE_VERSION = 1


def read_jsonl(path: str | Path) -> list[Row]:
    """Read object records and report malformed records with source line numbers."""
    with Path(path).open(encoding="utf-8") as stream:
        records = []
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


def write_csv(path: str | Path, rows: Iterable[Row], *, columns: Iterable[str] = ()) -> Path:
    """Export dynamic record fields and preserve nested values as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = list(rows)
    fields = list(dict.fromkeys([*columns, *(key for record in records for key in record)]))
    with path.open("w", encoding="utf-8", newline="") as stream:
        if fields:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            for record in records:
                writer.writerow({
                    key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                    for key, value in record.items()
                })
    return path


def normalize_answer(
    value: str, *, strip_terminal_punctuation: bool = False,
    character_replacements: Mapping[str, str] | None = None,
) -> str:
    """Normalize NFC, case, and whitespace; optional changes are exploratory."""
    normalized = unicodedata.normalize("NFC", value).lower()
    normalized = " ".join(normalized.split())
    if character_replacements:
        if any(len(source) != 1 for source in character_replacements):
            raise ValueError("Orthographic replacement keys must be single characters")
        normalized = unicodedata.normalize("NFC", normalized.translate(str.maketrans(character_replacements)))
    if strip_terminal_punctuation:
        normalized = re.sub(r"(?<=[^\W\d_])[.!?]\Z", "", normalized)
    return normalized


def token_f1(answer: str, reference: str) -> float:
    """Multiset token F1 using whitespace-separated normalized text."""
    answer_tokens, reference_tokens = answer.split(), reference.split()
    overlap = sum((Counter(answer_tokens) & Counter(reference_tokens)).values())
    total = len(answer_tokens) + len(reference_tokens)
    return 2 * overlap / total if total else 1.0


def character_similarity(answer: str, reference: str) -> float:
    """One minus Levenshtein distance divided by the longer code-point length."""
    if len(reference) > len(answer):
        answer, reference = reference, answer
    distances = list(range(len(reference) + 1))
    for i, first in enumerate(answer, 1):
        updated = [i]
        for j, second in enumerate(reference, 1):
            updated.append(min(updated[-1] + 1, distances[j] + 1, distances[j - 1] + (first != second)))
        distances = updated
    return 1 - distances[-1] / len(answer) if answer else 1.0


def review_record_digest(record: Row) -> str:
    """Hash the private prediction route and the exact blinded display content."""
    kind = record.get("review_kind")
    if not isinstance(kind, str) or kind not in REVIEW_ROUTES:
        raise ValueError("Unknown blinded review kind")
    route = {key: record.get(key) for key in REVIEW_ROUTES[kind]}
    if any(not isinstance(value, str) or not value.strip() for value in route.values()):
        raise ValueError("Incomplete prediction route in blinded review record")
    if kind == "pair" and route["answer_a_origin"] not in {"baseline", "challenger"}:
        raise ValueError("Invalid answer order in blinded review record")
    public_sha = record.get("review_public_sha256")
    if not _sha256(public_sha) or any(not _sha256(value) for key, value in route.items() if key.endswith("_sha256")):
        raise ValueError("Missing or invalid prediction or review content digest")
    return object_digest({"version": REVIEW_BUNDLE_VERSION, "kind": kind, "route": route, "public_sha256": public_sha})


def _sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def review_task_digest(bundle_sha256: str, record_sha256: str) -> str:
    return object_digest({"version": REVIEW_BUNDLE_VERSION, "bundle": bundle_sha256, "record": record_sha256})


def verify_review_binding(record: Row) -> str:
    """Check that a finalized review still matches its content-linked task ID."""
    if any(not _sha256(record.get(field)) for field in REVIEW_BINDING_FIELDS):
        raise ValueError("Missing or invalid blinded review digest")
    record_sha = review_record_digest(record)
    task_sha = review_task_digest(record["review_bundle_sha256"], record_sha)
    if task_sha != record["review_task_sha256"] or record.get("task_id") != f"hv-review-v1-{task_sha}":
        raise ValueError("Blinded review task does not match its bundle and prediction route")
    fields = REVIEW_DISPLAY_FIELDS[record["review_kind"]]
    if any(field in record for field in fields) and (
        not all(field in record for field in fields)
        or object_digest({field: record[field] for field in fields}) != record["review_public_sha256"]
    ):
        raise ValueError("Decision display content differs from the blinded task")
    return record_sha


def _review_label(value: Any, name: str) -> bool:
    if name == "error_labels":
        return value is None or isinstance(value, list) and all(isinstance(label, str) and label for label in value)
    return value is None or type(value) is bool


def verify_review_decision(record: Row, kind: str) -> None:
    """Verify both original judgments, final labels, and separate adjudication where needed."""
    if record.get("review_kind") != kind:
        raise ValueError("Wrong blinded review kind for decision")
    verify_review_binding(record)
    labels = REVIEW_LABELS[kind]
    final = {label: record[label] for label in labels if label in record}
    if not final or any(not _review_label(value, label) for label, value in final.items()):
        raise ValueError("Review decision needs valid final labels")
    reviews = record.get("reviews")
    if not isinstance(reviews, list) or len(reviews) != 2:
        raise ValueError("Review decision needs two original independent judgments")
    judgments, reviewer_ids = [], []
    for review in reviews:
        if not isinstance(review, dict) or any(review.get(field) != record[field] for field in ("task_id", *REVIEW_BINDING_FIELDS)):
            raise ValueError("Original judgment does not match the reviewed task")
        reviewer = review.get("reviewer_id")
        values = review.get("judgments")
        if not isinstance(reviewer, str) or not reviewer.strip() or reviewer != reviewer.strip():
            raise ValueError("Original judgment needs a nonempty reviewer ID")
        if not isinstance(values, dict) or not final.keys() <= values.keys() or values.keys() - set(labels) or any(
            not _review_label(value, label) for label, value in values.items()
        ):
            raise ValueError("Original judgment does not cover the final review labels")
        reviewer_ids.append(reviewer)
        judgments.append({label: values[label] for label in final})
    declared_reviewers = record.get("reviewer_ids")
    if (
        len({reviewer.casefold() for reviewer in reviewer_ids}) != 2 or not isinstance(declared_reviewers, list)
        or not all(isinstance(reviewer, str) for reviewer in declared_reviewers)
        or sorted(reviewer_ids) != sorted(declared_reviewers)
    ):
        raise ValueError("Final review must identify its two distinct original reviewers")
    status = record.get("decision_status")
    if status not in REVIEW_STATUSES[kind]:
        raise ValueError("Invalid finalized review status")
    if kind == "pair" and ((type(final["semantic_equivalent"]) is bool) != (status in {"accepted", "adjudicated"})):
        raise ValueError("Pair decision status disagrees with its semantic label")
    agreed = judgments[0] == judgments[1] == final
    if status == "accepted" and not agreed:
        raise ValueError("Accepted review must match both independent judgments")
    if status in {"uninterpretable", "unresolved", "adjudicated"} and (
        not isinstance(record.get("decision_reason"), str) or not record["decision_reason"].strip()
    ):
        raise ValueError("Adjudicated, uninterpretable and unresolved reviews require a reason")
    if status == "adjudicated" or status == "uninterpretable" and not agreed:
        adjudicator = record.get("adjudicator_id")
        if (not isinstance(adjudicator, str) or not adjudicator.strip()
                or adjudicator.strip().casefold() in {reviewer.casefold() for reviewer in reviewer_ids}):
            raise ValueError("Review requires an adjudicator distinct from both original reviewers")


def _rating_index(
    ratings: Iterable[Row], keys: tuple[str, ...], labels: tuple[str, ...], *, strict: bool = False,
) -> dict:
    index = {}
    kind = "pair" if keys == PAIR_REVIEW_KEYS else "answer"
    for rating in ratings:
        key = tuple(rating.get(name) for name in keys)
        if not all(isinstance(part, str) and part.strip() for part in key):
            raise ValueError(f"Missing human rating key {keys}")
        if key in index:
            raise ValueError(f"Duplicate finalized human rating for {key}")
        reviewer_ids = rating.get("reviewer_ids")
        if (
            rating.get("decision_status") not in REVIEW_STATUSES[kind]
            or not isinstance(reviewer_ids, list)
            or any(not isinstance(identifier, str) or not identifier.strip() for identifier in reviewer_ids)
            or len(set(reviewer_ids)) < 2
        ):
            raise ValueError(f"Human rating for {key} needs a final decision and distinct reviewer IDs")
        if any(type(rating.get(label)) is not bool and rating.get(label) is not None for label in labels):
            raise ValueError(f"Human rating labels for {key} must be bool or null")
        if strict or any(field in rating for field in REVIEW_BINDING_FIELDS):
            verify_review_decision(rating, kind)
        index[key] = rating
    return index


def _prediction_key(row: Row) -> tuple[str, str, str]:
    keys = tuple(row.get(field) for field in ("model", "condition", "sample_id"))
    if not all(isinstance(part, str) and part.strip() for part in keys):
        raise ValueError("Predictions require model, condition, and sample_id strings")
    return keys


def _answer_digest(row: Row) -> str:
    fields = (
        "run_id", "prediction_id", "record_sha256", "approval_sha256", "model", "model_revision",
        "condition", "sample_id", "qa_id", "image_id",
        "presented_image_id", "question", "requested_language", "reference", "raw_output", "answer", "status",
    )
    return object_digest({field: row.get(field) for field in fields})


def evaluate_predictions(rows: Iterable[Row], *, ratings: Iterable[Row] = (), confirmatory: bool = False) -> list[Row]:
    """Score terminal predictions; human correctness and language compliance are nullable."""
    labels = ("semantic_correct", "language_compliant")
    rating_index = _rating_index(ratings, ANSWER_REVIEW_KEYS, labels, strict=confirmatory)
    scores = []
    seen = set()
    for row in rows:
        key = _prediction_key(row)
        if key in seen:
            raise ValueError(f"Duplicate prediction for {key}")
        seen.add(key)
        for name in ("qa_id", "image_id"):
            if row.get(name) is None or not str(row[name]).strip():
                raise ValueError(f"Prediction {key} lacks {name}")
        status, reference, answer = row.get("status"), row.get("reference"), row.get("answer")
        if status not in {"ok", "error"}:
            raise ValueError(f"Unexpected terminal prediction status for {key}: {status!r}")
        if not isinstance(reference, str) or not normalize_answer(reference):
            raise ValueError(f"Prediction {key} lacks a nonempty reference")
        score = dict(row, **dict.fromkeys(SCORE_FIELDS), **dict.fromkeys(labels))
        score["answer_sha256"] = _answer_digest(row)
        score["normalized_answer"] = None
        score["operational_exact_match"] = 0
        if status == "ok":
            if not isinstance(answer, str):
                raise ValueError(f"Successful prediction {key} lacks a string answer")
            hypothesis, target = normalize_answer(answer), normalize_answer(reference)
            score.update(
                raw_exact_match=int(answer == reference),
                normalized_exact_match=int(hypothesis == target),
                token_f1=token_f1(hypothesis, target),
                character_similarity=character_similarity(hypothesis, target),
                normalized_answer=hypothesis,
                operational_exact_match=int(hypothesis == target),
            )
            rating = rating_index.get(key, {})
            if rating.get("answer_sha256", score["answer_sha256"]) != score["answer_sha256"]:
                raise ValueError(f"Human rating refers to a different answer for {key}")
            score.update({label: rating.get(label) for label in labels})
        elif key in rating_index:
            raise ValueError(f"Human answer rating supplied for unavailable prediction {key}")
        scores.append(score)
    if unknown := rating_index.keys() - seen:
        raise ValueError(f"Human rating keys absent from predictions: {sorted(unknown)}")
    return scores


def _mean_present(values: Iterable[int | float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def summarize_scores(
    rows: Iterable[Row], *, by: tuple[str, ...] = ("model", "condition"),
) -> list[Row]:
    """Report denominators and rate means at the requested grouping granularity."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(field) for field in by)].append(row)
    result = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        result.append({
            **dict(zip(by, key)),
            "eligible": len(group),
            "successful": sum(row["status"] == "ok" for row in group),
            "failed": sum(row["status"] == "error" for row in group),
            "failed_rate": mean(row["status"] == "error" for row in group),
            "image_groups": len({row["image_id"] for row in group}),
            "semantic_rated": sum(row["semantic_correct"] is not None for row in group),
            "language_rated": sum(row["language_compliant"] is not None for row in group),
            **{field: _mean_present(row[field] for row in group) for field in (*SCORE_FIELDS, "semantic_correct", "language_compliant")},
        })
    return result


def canonical_variant(value: Any) -> str | None:
    if value is None or value == "":
        return None
    key = str(value).strip().lower()
    return VARIANT_TYPES.get(key, key)


def _verify_model_provenance(selected: list[Row], confirmatory: bool) -> None:
    if not selected:
        return
    if confirmatory and any(row.get("run_mode") != "confirmatory" for row in selected):
        raise ValueError("Confirmatory comparison requires confirmatory prediction runs")
    for field in ("run_id", "model_revision", "dataset_revision", "manifest_sha256", "approval_sha256", "prompt_version"):
        values = {row.get(field) for row in selected if row.get(field) is not None}
        if len(values) > 1:
            raise ValueError(f"Paired records contain incompatible {field} values")
    if confirmatory:
        for field in ("manifest_sha256", "approval_sha256"):
            if any(not row.get(field) for row in selected):
                raise ValueError(f"Confirmatory paired records require {field}")


def pair_scores(
    rows: Iterable[Row], model: str, baseline: str, challenger: str, *,
    confirmatory: bool = True, variant_type: str | None = None,
    pair_ratings: Iterable[Row] = (),
) -> list[Row]:
    """Pair through original QA and image identity; keep terminal failures in the cohort."""
    if baseline == challenger:
        raise ValueError("Paired conditions must be distinct")
    ratings = _rating_index(pair_ratings, PAIR_REVIEW_KEYS, ("semantic_equivalent",), strict=confirmatory)
    requested_type = canonical_variant(variant_type)
    baselines: dict[str, Row] = {}
    challengers: dict[str, list[Row]] = defaultdict(list)
    seen = set()
    selected = []
    for row in rows:
        if row.get("model") != model or row.get("condition") not in {baseline, challenger}:
            continue
        condition = row["condition"]
        observed_type = canonical_variant(row.get("variant_type"))
        if condition == challenger:
            if requested_type is not None and observed_type != requested_type:
                continue
            if confirmatory and observed_type is not None and (
                row.get("validation_status") != "validated" or not row.get("variant_provenance")
            ):
                continue
        key = _prediction_key(row)
        if key in seen:
            raise ValueError(f"Duplicate prediction for {key}")
        seen.add(key)
        selected.append(row)
        qa_id = str(row["qa_id"])
        if condition == baseline:
            if qa_id in baselines:
                raise ValueError(f"Multiple baseline predictions for original QA {qa_id}")
            baselines[qa_id] = row
        else:
            if challengers[qa_id] and observed_type is None:
                raise ValueError(f"Multiple non-variant challenger predictions for original QA {qa_id}")
            challengers[qa_id].append(row)
    _verify_model_provenance(selected, confirmatory)
    if not challengers:
        return []
    missing = set(challengers) - set(baselines)
    if requested_type is None and all(not canonical_variant(row.get("variant_type")) for group in challengers.values() for row in group):
        missing.update(set(baselines) - set(challengers))
    if missing:
        raise ValueError(f"Paired cohort lacks condition records for {len(missing)} QAs; first missing QA: {min(missing)}")
    pairs = []
    for qa_id, group in challengers.items():
        first = baselines[qa_id]
        for second in group:
            if str(first["image_id"]) != str(second["image_id"]):
                raise ValueError(f"Paired records disagree on image identity for original QA {qa_id}")
            variant = canonical_variant(second.get("variant_type"))
            if variant and (
                first.get("requested_language") != second.get("requested_language")
                or first["reference"] != second["reference"]
            ):
                raise ValueError(f"Variant changes reference or requested language for original QA {qa_id}")
            first_score, second_score = first["normalized_exact_match"], second["normalized_exact_match"]
            complete = first_score is not None and second_score is not None
            rating = ratings.get((model, baseline, challenger, first["sample_id"], second["sample_id"]), {})
            equivalent = rating.get("semantic_equivalent")
            first_answer, second_answer = first["normalized_answer"], second["normalized_answer"]
            if rating:
                if not complete or not first_answer or not second_answer:
                    raise ValueError(f"Semantic pair rating supplied for unavailable or empty answers for QA {qa_id}")
                for side, row in (("baseline", first), ("challenger", second)):
                    digest = rating.get(f"{side}_answer_sha256")
                    if (confirmatory or digest is not None) and digest != row["answer_sha256"]:
                        raise ValueError(f"Human pair rating does not match the stored {side} answer for QA {qa_id}")
            if not complete:
                semantic_review_status = "inference_unavailable"
            elif not first_answer or not second_answer:
                semantic_review_status = "empty_answer"
            elif equivalent is not None:
                semantic_review_status = "rated"
            else:
                semantic_review_status = rating.get("decision_status", "unreviewed")
                if semantic_review_status not in {"uninterpretable", "unresolved"}:
                    semantic_review_status = "unreviewed"
            # Lexical consistency compares answers only in the same requested language.
            same_language = first.get("requested_language") == second.get("requested_language")
            agreement = int(first_answer == second_answer) if complete and same_language and first_answer and second_answer else None
            pairs.append({
                "model": model, "baseline_condition": baseline, "challenger_condition": challenger,
                "qa_id": qa_id, "image_id": str(first["image_id"]), "category": first.get("category"),
                "baseline_sample_id": first["sample_id"], "challenger_sample_id": second["sample_id"],
                "variant_type": variant, "variant_subtype": second.get("variant_type"), "severity": second.get("severity"),
                "validated": bool(second.get("validation_status") == "validated" and second.get("variant_provenance")),
                "baseline_question": first.get("question"), "challenger_question": second.get("question"),
                "baseline_answer": first.get("answer"), "challenger_answer": second.get("answer"),
                "baseline_answer_sha256": first["answer_sha256"], "challenger_answer_sha256": second["answer_sha256"],
                "baseline_reference": first["reference"], "challenger_reference": second["reference"],
                "baseline_status": first["status"], "challenger_status": second["status"],
                "baseline_score": first_score, "challenger_score": second_score,
                "operational_difference": first["operational_exact_match"] - second["operational_exact_match"],
                "complete_case_difference": first_score - second_score if complete else None,
                "lower_difference": (first_score if first_score is not None else 0) - (second_score if second_score is not None else 1),
                "upper_difference": (first_score if first_score is not None else 1) - (second_score if second_score is not None else 0),
                "normalized_answer_agrees": agreement,
                "transition": f"{first_score}->{second_score}" if complete else None,
                "semantic_non_equivalent": int(not equivalent) if equivalent is not None else None,
                "semantic_review_status": semantic_review_status,
                "semantic_lower": int(equivalent is False),
                "semantic_upper": int(equivalent is not True),
            })
    return pairs
