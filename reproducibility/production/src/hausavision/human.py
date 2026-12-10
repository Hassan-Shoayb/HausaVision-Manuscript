"""Human scoring templates and separation of automated flags from confirmed labels."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable

from .config import object_digest
from .evaluation import (
    ANSWER_REVIEW_KEYS, REVIEW_BINDING_FIELDS, REVIEW_BUNDLE_VERSION, REVIEW_DISPLAY_FIELDS,
    REVIEW_ROUTES, Row, review_record_digest, review_task_digest, verify_review_binding,
    verify_review_decision,
)

ERROR_TAXONOMY = frozenset({
    "visual_grounding", "counting", "object_recognition", "colour",
    "spatial_reasoning", "language_comprehension", "orthographic_sensitivity",
    "lexical_ambiguity", "grammatical_interpretation", "code_switching",
    "translation", "answer_generation", "language_mismatch", "hallucination",
    "reference_problem", "ambiguous_or_unanswerable", "uncertain_cause",
})


def error_candidates(
    scores: Iterable[Row], *, annotations: Iterable[Row] = (), confirmatory: bool = False,
) -> list[Row]:
    """Report automatic flags and independently adjudicated error labels separately."""
    annotations = list(annotations)
    review_index = {}
    for annotation in annotations:
        key = tuple(annotation.get(field) for field in ANSWER_REVIEW_KEYS)
        if not all(isinstance(part, str) and part.strip() for part in key) or key in review_index:
            raise ValueError(f"Invalid or duplicate error annotation key: {key}")
        raters = annotation.get("reviewer_ids")
        labels = annotation.get("error_labels")
        if (
            annotation.get("decision_status") not in ("accepted", "adjudicated")
            or not isinstance(raters, list)
            or not all(isinstance(rater, str) and rater.strip() for rater in raters)
            or len(set(raters)) < 2
            or not isinstance(labels, list)
            or not all(isinstance(label, str) and label in ERROR_TAXONOMY for label in labels)
            or len(labels) != len(set(labels))
        ):
            raise ValueError(f"Invalid finalized error annotation for {key}")
        if confirmatory or any(field in annotation for field in REVIEW_BINDING_FIELDS):
            verify_review_decision(annotation, "answer")
        review_index[key] = annotation
    result = []
    seen = set()
    for score in scores:
        key = tuple(score[field] for field in ANSWER_REVIEW_KEYS)
        seen.add(key)
        if key in review_index:
            annotation = review_index[key]
            if score["status"] != "ok":
                raise ValueError(f"Human error annotation supplied for unavailable prediction {key}")
            if annotation.get("answer_sha256", score["answer_sha256"]) != score["answer_sha256"]:
                raise ValueError(f"Human error annotation refers to a different answer for {key}")
        flags = []
        if score["status"] == "error":
            flags.append("inference_failed")
        else:
            if not score["answer"].strip():
                flags.append("empty_answer")
            if score["normalized_exact_match"] == 0:
                flags.append("lexical_mismatch")
            if score["semantic_correct"] is False:
                flags.append("human_semantic_incorrect")
            if score["language_compliant"] is False:
                flags.append("human_language_mismatch")
        if flags or key in review_index:
            result.append({
                **{field: score.get(field) for field in (
                    "model", "condition", "sample_id", "qa_id", "image_id", "category",
                    "question", "requested_language", "reference", "answer", "status",
                )},
                "detected_flags": flags,
                "human_error_labels": review_index[key]["error_labels"] if key in review_index else None,
            })
    if unknown := review_index.keys() - seen:
        raise ValueError(f"Error annotations absent from predictions: {sorted(unknown)}")
    return result


def answer_rating_templates(scores: Iterable[Row]) -> list[Row]:
    """List review tasks; human judgment values start unset."""
    return [
        {
            **{field: score.get(field) for field in (
                "model", "condition", "sample_id", "image_id", "question", "requested_language", "answer", "answer_sha256",
            )},
            "semantic_correct": None,
            "language_compliant": None,
            "error_labels": None,
            "reviewer_ids": [],
            "decision_status": "pending",
            "review_kind": "answer",
        }
        for score in scores if score["status"] == "ok"
    ]


def pair_rating_templates(pairs: Iterable[Row]) -> list[Row]:
    """List actual available answer pairs for independent human review."""
    return [
        {
            **{field: pair[field] for field in (
                "model", "baseline_condition", "challenger_condition", "baseline_sample_id",
                "challenger_sample_id", "image_id", "qa_id", "baseline_question", "challenger_question",
                "baseline_answer", "challenger_answer", "baseline_answer_sha256", "challenger_answer_sha256",
            )},
            "semantic_equivalent": None,
            "reviewer_ids": [],
            "decision_status": "pending",
            "review_kind": "pair",
        }
        for pair in pairs if pair["baseline_status"] == pair["challenger_status"] == "ok"
        and pair["baseline_answer"].strip() and pair["challenger_answer"].strip()
    ]


def _bundle_digest(record_digests: Iterable[str]) -> str:
    return object_digest({"version": REVIEW_BUNDLE_VERSION, "records": sorted(record_digests)})


def blind_review_tasks(templates: Iterable[Row], *, seed: int) -> tuple[list[Row], list[Row]]:
    """Randomize blinded tasks and bind every private route to this exact bundle."""
    templates = sorted(templates, key=object_digest)
    randomizer = random.Random(seed)
    randomizer.shuffle(templates)
    prepared = []
    seen = set()
    for template in templates:
        kind = template.get("review_kind")
        if not isinstance(kind, str) or kind not in REVIEW_ROUTES:
            raise ValueError("Unknown review template kind")
        key = {field: template[field] for field in REVIEW_ROUTES[kind] if field != "answer_a_origin"}
        identity = (kind, *key.values())
        if identity in seen:
            raise ValueError("Duplicate prediction route in blinded review bundle")
        seen.add(identity)
        task = dict(template)
        if kind == "pair":
            order = ("baseline", "challenger") if randomizer.getrandbits(1) else ("challenger", "baseline")
            key["answer_a_origin"] = order[0]
            for field in ("answer", "question"):
                for name, origin in zip(("a", "b"), order):
                    task[f"{field}_{name}"] = template[f"{origin}_{field}"]
        visible = {field: task[field] for field in REVIEW_DISPLAY_FIELDS[kind]}
        public_sha = object_digest(visible)
        key.update(review_kind=kind, review_public_sha256=public_sha)
        prepared.append((visible, key, review_record_digest(key)))
    bundle_sha = _bundle_digest(digest for _, _, digest in prepared)
    blinded, private_key = [], []
    for visible, key, record_sha in prepared:
        task_sha = review_task_digest(bundle_sha, record_sha)
        metadata = {"review_kind": key["review_kind"], "review_public_sha256": key["review_public_sha256"],
                    "review_bundle_sha256": bundle_sha, "review_task_sha256": task_sha,
                    "task_id": f"hv-review-v1-{task_sha}"}
        null_labels = {"semantic_equivalent": None} if key["review_kind"] == "pair" else {
            "semantic_correct": None, "language_compliant": None, "error_labels": None,
        }
        blinded.append(dict(visible, **metadata, **null_labels, reviewer_ids=[], reviews=[], decision_status="pending"))
        private_key.append(key | metadata)
    return blinded, private_key


def attach_review_keys(
    decisions: Iterable[Row], private_key: Iterable[Row], *, public_tasks: Iterable[Row] | None = None,
) -> list[Row]:
    """Join finalized decisions only to the complete matching private bundle."""
    lookup = {}
    record_digests = []
    bundle_digests = set()
    for key in private_key:
        task_id = key.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in lookup:
            raise ValueError("Review key has a missing or duplicate task ID")
        record_digests.append(verify_review_binding(key))
        bundle_digests.add(key["review_bundle_sha256"])
        lookup[task_id] = key
    if lookup and bundle_digests != {_bundle_digest(record_digests)}:
        raise ValueError("Private review index is incomplete or contains different review bundles")
    if public_tasks is not None:
        matched = set()
        for task in public_tasks:
            task_id = task.get("task_id")
            if not isinstance(task_id, str) or task_id not in lookup or task_id in matched:
                raise ValueError("Public review packet has an unknown or duplicate task ID")
            key = lookup[task_id]
            if any(task.get(field) != key[field] for field in ("review_kind", *REVIEW_BINDING_FIELDS)):
                raise ValueError("Public review packet has mismatched task fingerprints")
            fields = REVIEW_DISPLAY_FIELDS[key["review_kind"]]
            if any(field not in task for field in fields):
                raise ValueError("Public review packet has an incomplete task display")
            verify_review_binding(task | key)
            matched.add(task_id)
        if matched != lookup.keys():
            raise ValueError("Public review packet does not cover the complete private key")
    finalized = []
    seen = set()
    for decision in decisions:
        task_id = decision.get("task_id")
        if not isinstance(task_id, str) or task_id not in lookup or task_id in seen:
            raise ValueError("Review decision has an unknown or duplicate task ID")
        key = lookup[task_id]
        for field in ("review_kind", *REVIEW_BINDING_FIELDS):
            if decision.get(field) != key[field]:
                raise ValueError("Review decision does not match the blinded task fingerprints")
        if any(field in decision and decision[field] != key[field] for field in REVIEW_ROUTES[key["review_kind"]]):
            raise ValueError("Review decision supplies a mismatched private route")
        seen.add(task_id)
        result = {**decision, **key}
        verify_review_decision(result, key["review_kind"])
        finalized.append(result)
    return finalized


def cohens_kappa(judgments: Iterable[tuple[str | bool | None, str | bool | None]]) -> Row:
    """Compute nominal two-rater kappa with explicit missing and degeneracy counts."""
    judgments = list(judgments)
    paired = [(left, right) for left, right in judgments if left is not None and right is not None]
    count = len(paired)
    summary = {"total": len(judgments), "rated_by_both": count, "missing": len(judgments) - count,
               "raw_agreement": None, "kappa": None}
    if count:
        left_counts = Counter(left for left, _ in paired)
        right_counts = Counter(right for _, right in paired)
        agreement = sum(left == right for left, right in paired) / count
        expected = sum(left_count * right_counts[label] for label, left_count in left_counts.items()) / count ** 2
        summary.update(raw_agreement=agreement, kappa=(agreement - expected) / (1 - expected) if expected < 1 else None)
    return summary
