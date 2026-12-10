"""Replay the reduced exploratory study's cross-author variant decisions."""

from collections import Counter
import re

from . import annotations as ann
from .config import object_digest


PURPOSE = "two_author_exploratory"
REVISION = "reduced-v1"
AUTHORS = {"hassan-shaibu": "Hassan Shaibu", "jibrin-abdullahi-dallatu": "Jibrin Abdullahi Dallatu"}
TARGET = 20
DISPOSITIONS = ("accepted", "rejected", "uncertain")
CRITERION_CHOICES = ("yes", "no", "uncertain")
SCOPE_DIGESTS = ("manifest_sha256", "assignments_sha256", "annotation_decision_sha256")


def other_author(actor):
    return next(author for author in AUTHORS if author != actor)


def make_task(row, variant_type, drafter):
    if variant_type not in ann.CORE_VARIANT_TYPES or drafter not in AUTHORS or row["split"] != "test":
        raise ValueError("A reduced assignment must use an eligible test QA, core variant type and designated drafter")
    if variant_type == "hooked_letter" and not any(letter in row["ques_ha"] for letter in ann.HOOKED_LETTERS):
        raise ValueError("A hooked-letter assignment requires a hooked letter in the original Hausa question")
    return {"task_id": f"reduced-{row['qa_id']}-{variant_type}", "qa_id": row["qa_id"], "variant_type": variant_type,
            "image_id": row["image_id"], "source_fingerprint": ann.source_fingerprint(row), "drafter": drafter}


def task_index(tasks, manifest_rows):
    rows = {row["qa_id"]: row for row in manifest_rows}
    keys = set()
    families = {"orthography": {}, "paraphrase": {}}
    for task in tasks:
        source = rows.get(task["qa_id"])
        if source is None or task != make_task(source, task["variant_type"], task["drafter"]):
            raise ValueError("Reduced assignment does not match the eligible source QA")
        family = "paraphrase" if task["variant_type"] == "paraphrase" else "orthography"
        image = task["image_id"]
        if image in families[family] or task["task_id"] in keys:
            raise ValueError("At most one reduced assignment per image and perturbation family is allowed")
        keys.add(task["task_id"])
        families[family][image] = (task["qa_id"], task["drafter"])
    if families["orthography"] != families["paraphrase"] or len(families["paraphrase"]) != TARGET:
        raise ValueError(f"The reduced sample needs {TARGET} matched distinct-image assignments per family")
    if Counter(drafter for _, drafter in families["paraphrase"].values()) != {author: TARGET // 2 for author in AUTHORS}:
        raise ValueError("Assign ten drafts per family to each author")
    return rows


def index_records(records, expected):
    index = {}
    for record in records:
        key = record["task_id"]
        if key not in expected or key in index:
            raise ValueError("Unexpected or duplicate reduced annotation task ID")
        index[key] = record
    if index.keys() != expected:
        raise ValueError("Incomplete reduced annotation returns")
    return index


def validate_drafts(tasks, rows, drafts):
    indexed = index_records(drafts, {task["task_id"] for task in tasks})
    candidates = ann.new_store()
    for task in tasks:
        draft = indexed[task["task_id"]]
        required = {"task_id", "actor", "task_sha256", "disposition", "question", "origin", "notes"}
        if (draft.keys() != required or draft["actor"] != task["drafter"] or draft["task_sha256"] != object_digest(task)
                or not isinstance(draft["notes"], str)):
            raise ValueError("Draft has the wrong author, fields or source fingerprint")
        if draft["disposition"] == "drafted":
            if draft["origin"] == "machine_assisted" and not draft["notes"].strip():
                raise ValueError("Machine-assisted drafts require a provenance note")
            ann.add_candidate(candidates, rows[task["qa_id"]], candidate_id=task["task_id"],
                              variant_type=task["variant_type"], question=draft["question"], author_id=draft["actor"],
                              origin=draft["origin"], notes=draft["notes"])
        elif (draft["disposition"] not in ("rejected", "uncertain") or draft["question"] or draft["origin"]
              or not draft["notes"].strip()):
            raise ValueError("An unavailable draft needs a rejection or uncertainty disposition and short reason")
    return {candidate["candidate_id"]: candidate for candidate in candidates["candidates"]}


def validate_reviews(candidates, reviews):
    indexed = index_records(reviews, set(candidates))
    for key, review in indexed.items():
        candidate = candidates[key]
        judgments = review["judgments"]
        if (review.keys() != {"task_id", "actor", "candidate_sha256", "judgments", "notes"}
                or review["actor"] != other_author(candidate["author_id"])
                or review["candidate_sha256"] != object_digest(candidate) or not isinstance(judgments, dict)
                or set(judgments) != set(ann.CRITERIA)
                or any(choice not in CRITERION_CHOICES for choice in judgments.values())
                or not isinstance(review["notes"], str) or ("no" in judgments.values() or "uncertain" in judgments.values())
                and not review["notes"].strip()):
            raise ValueError("Cross-author review must check every criterion on this exact wording, with reasons for concerns")
    return indexed


def disputed(reviews):
    return {key for key, review in reviews.items() if set(review["judgments"].values()) != {"yes"}}


def consensus_outcomes(candidates, reviews, returns):
    existing = disputed(reviews)
    indexed = {}
    for decision in returns:
        key = decision["task_id"]
        actor = decision["actor"]
        if (decision.keys() != {"task_id", "actor", "candidate_sha256", "review_sha256", "disposition", "notes"}
                or key not in existing or actor not in AUTHORS or (key, actor) in indexed
                or decision["candidate_sha256"] != object_digest(candidates[key])
                or decision["review_sha256"] != object_digest(reviews[key])
                or decision["disposition"] not in DISPOSITIONS or not isinstance(decision["notes"], str)
                or not decision["notes"].strip()):
            raise ValueError("Consensus must preserve both named authors’ reasoned dispositions for this exact draft and review")
        indexed[key, actor] = decision["disposition"]
    final = {}
    for key in existing:
        values = [indexed.get((key, actor)) for actor in AUTHORS]
        final[key] = values[0] if values[0] is not None and values[0] == values[1] else "uncertain"
    return final


def validate_ledger(ledger, manifest_rows, manifest_sha256):
    """Return eligible confirmed variants without treating co-author agreement as independent adjudication."""
    try:
        scope = ledger["scope"]
        if (ledger.keys() != {"schema_version", "scope", "tasks", "drafts", "cross_reviews", "consensus"}
                or type(ledger["schema_version"]) is not int or ledger["schema_version"] != 1
                or set(scope) != {*SCOPE_DIGESTS, "purpose", "split", "plan_sha256"}
                or scope["purpose"] != PURPOSE or scope["split"] != "test"
                or scope["manifest_sha256"] != manifest_sha256
                or any(not re.fullmatch(r"[0-9a-f]{64}", scope[key]) for key in (*SCOPE_DIGESTS, "plan_sha256"))
                or scope["plan_sha256"] != object_digest({"tasks": ledger["tasks"],
                                                            **{key: scope[key] for key in SCOPE_DIGESTS}})):
            raise ValueError("Reduced annotation ledger must bind its exact ordered assignments, cohort and approval")
        rows = task_index(ledger["tasks"], manifest_rows)
        candidates = validate_drafts(ledger["tasks"], rows, ledger["drafts"])
        reviews = validate_reviews(candidates, ledger["cross_reviews"])
        final = {draft["task_id"]: draft["disposition"] for draft in ledger["drafts"] if draft["disposition"] != "drafted"}
        final.update({key: "accepted" for key in candidates})
        final.update(consensus_outcomes(candidates, reviews, ledger["consensus"]))
        accepted = [candidate for key, candidate in candidates.items() if final[key] == "accepted"]
        summary = {kind: {status: 0 for status in DISPOSITIONS} for kind in ("orthography", "paraphrase")}
        for task in ledger["tasks"]:
            kind = "paraphrase" if task["variant_type"] == "paraphrase" else "orthography"
            summary[kind][final[task["task_id"]]] += 1
        return sorted(accepted, key=lambda candidate: (candidate["qa_id"], candidate["variant_id"])), summary
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed reduced cross-author annotation ledger") from exc
