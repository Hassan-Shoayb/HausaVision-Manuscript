"""Private, deterministic HaVQA variant pilot and staged human submissions."""

from collections import Counter
from copy import deepcopy
import base64
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

from PIL import Image

from . import annotations as ann
from .config import canonical_json, object_digest
from .data import load_image, load_manifest, manifest_paths
from .release import REVISION, file_sha256


SCHEMA_VERSION = 1
STAGES = ("draft", "review-meaning", "review-answer", "adjudicate", "revise")
MEANING_FIELDS = ann.CRITERIA[:2]
ANSWER_FIELDS = ann.CRITERIA[2:]
BENCHMARK_PURPOSE = "selected_test_annotation"


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_private(path: Path, content: str) -> None:
    """Write a new user-only artifact and refuse to overwrite previous submissions."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as stream:
        stream.write(content)
        stream.flush()
        path.hardlink_to(stream.name)


def write_json(path: Path, data: dict) -> None:
    write_private(path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _verified_rows(manifest: Path) -> tuple[list[dict], str, str]:
    manifest_sha = file_sha256(manifest)
    provenance_path = manifest_paths(manifest.parent)["provenance"]
    provenance = read_json(provenance_path)
    rows = load_manifest(manifest)
    if (provenance["dataset_revision"] != REVISION
            or provenance["manifest_sha256"]["candidate"] != manifest_sha
            or provenance["included_rows"]["candidate"] != dict(Counter(row["split"] for row in rows))):
        raise ValueError("annotation requires the generated, checksum-matched candidate manifest")
    splits: dict[str, str] = {}
    for row in rows:
        if row["split"] != row["source_split"] or splits.setdefault(row["image_id"], row["split"]) != row["split"]:
            raise ValueError("candidate manifest has a reassigned QA or cross-split image")
    return rows, manifest_sha, file_sha256(provenance_path)


def _tasks(rows: list[dict], seed: int, count: int) -> tuple[list[dict], int]:
    validation = sorted((row for row in rows if row["split"] == "validation"), key=lambda row: row["qa_id"])
    image_count = len({row["image_id"] for row in validation})
    if type(count) is not int or not 1 <= count <= image_count:
        raise ValueError(f"request between 1 and {image_count} validation images")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("pilot seed must be an unsigned 32-bit integer")
    random.Random(seed).shuffle(validation)
    pools: dict[bool, list[dict]] = {True: [], False: []}
    used: set[str] = set()
    for row in validation:
        hooked = any(letter in row["ques_ha"] for letter in ann.HOOKED_LETTERS)
        pools[hooked].append(row)
    tasks = []
    for index in range(count):
        preferred = index % 2 == 0
        row = next(candidate for pool in (preferred, not preferred) for candidate in pools[pool]
                   if candidate["image_id"] not in used)
        used.add(row["image_id"])
        orthographic = "hooked_letter" if any(letter in row["ques_ha"] for letter in ann.HOOKED_LETTERS) else "orthographic"
        for variant_type in ("paraphrase", orthographic):
            tasks.append({"task_id": f"pilot-{index+1:03d}-{variant_type}", "qa_id": row["qa_id"],
                          "image_id": row["image_id"], "category": row["category"], "variant_type": variant_type,
                          "source_fingerprint": ann.source_fingerprint(row)})
    return tasks, image_count


def build_plan(manifest: Path, *, seed: int = 42, count: int = 12) -> dict:
    rows, manifest_sha, provenance_sha = _verified_rows(manifest)
    tasks, image_count = _tasks(rows, seed, count)
    return {"schema_version": SCHEMA_VERSION, "purpose": "development_pilot", "split": "validation",
            "dataset_revision": REVISION, "manifest_sha256": manifest_sha, "provenance_sha256": provenance_sha,
            "seed": seed, "image_count": count, "eligible_images": image_count,
            "core_variant_types": list(ann.CORE_VARIANT_TYPES), "tasks": tasks}


def _benchmark_plan(
    rows: list[dict], manifest_sha: str, provenance_sha: str, provenance: dict,
    assignments_json: str, decision_json: str,
) -> dict:
    assignments = json.loads(assignments_json)
    decision = json.loads(decision_json)
    assignments_sha = sha256(assignments_json.encode("utf-8")).hexdigest()
    _exact_fields(decision, {"schema_version", "approved_for_annotation", "decision_date", "authors",
                             "protocol_revision", "manifest_sha256", "assignments_sha256", "prior_exposure"})
    authors = decision["authors"]
    if (type(decision["schema_version"]) is not int or decision["schema_version"] != SCHEMA_VERSION
            or decision["approved_for_annotation"] is not True
            or decision["manifest_sha256"] != manifest_sha or decision["assignments_sha256"] != assignments_sha
            or not isinstance(authors, list) or not authors
            or not all(isinstance(author, str) and author.strip() for author in authors)):
        raise ValueError("test annotation needs a dated author decision approving these exact manifest and assignments")
    entered_date = ann._text(decision["decision_date"], "decision_date")
    if date.fromisoformat(entered_date).isoformat() != entered_date:
        raise ValueError("decision_date must use YYYY-MM-DD")
    ann._text(decision["protocol_revision"], "protocol_revision")
    exposure = decision["prior_exposure"]
    _exact_fields(exposure, {"assessment", "near_duplicate_assessment", "excluded_image_ids"})
    ann._text(exposure["assessment"], "prior exposure assessment")
    ann._text(exposure["near_duplicate_assessment"], "near-duplicate assessment")
    excluded = exposure["excluded_image_ids"]
    if (not isinstance(excluded, list) or not all(isinstance(item, str) for item in excluded)
            or set(excluded) != set(provenance["prior_development_exposure"])
            or {row["image_id"] for row in rows} & set(excluded)):
        raise ValueError("author-declared exposure exclusions must match the prepared manifest and remain excluded")
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("assignments must be a nonempty JSON list of test QA and variant-type records")
    by_id = {row["qa_id"]: row for row in rows if row["split"] == "test"}
    tasks = []
    seen = set()
    for assignment in assignments:
        _exact_fields(assignment, {"qa_id", "variant_type"})
        qa_id, variant = assignment["qa_id"], assignment["variant_type"]
        if type(qa_id) is not int or qa_id not in by_id:
            raise ValueError(f"assignment must use an eligible test QA ID: {qa_id!r}")
        if variant not in (*ann.CORE_VARIANT_TYPES, "code_switching") or (qa_id, variant) in seen:
            raise ValueError(f"duplicate or unsupported benchmark assignment: {(qa_id, variant)!r}")
        seen.add((qa_id, variant))
        row = by_id[qa_id]
        if variant == "hooked_letter" and not any(letter in row["ques_ha"] for letter in ann.HOOKED_LETTERS):
            raise ValueError(f"hooked-letter assignment has no hooked source letter for QA {qa_id}")
        tasks.append({"task_id": f"test-{qa_id}-{variant}", "qa_id": qa_id, "variant_type": variant,
                      "category": row["category"], "image_id": row["image_id"],
                      "source_fingerprint": ann.source_fingerprint(row)})
    return {"schema_version": SCHEMA_VERSION, "purpose": BENCHMARK_PURPOSE, "split": "test",
            "dataset_revision": REVISION, "manifest_sha256": manifest_sha, "provenance_sha256": provenance_sha,
            "assignments_json": assignments_json, "assignments_sha256": assignments_sha,
            "annotation_decision_json": decision_json,
            "annotation_decision_sha256": sha256(decision_json.encode("utf-8")).hexdigest(),
            "image_count": len({task["image_id"] for task in tasks}),
            "eligible_images": len({row["image_id"] for row in by_id.values()}),
            "core_variant_types": list(ann.CORE_VARIANT_TYPES), "tasks": tasks}


def build_benchmark_plan(manifest: Path, assignments_json: str, decision_json: str) -> dict:
    rows, manifest_sha, provenance_sha = _verified_rows(manifest)
    provenance = read_json(manifest_paths(manifest.parent)["provenance"])
    return _benchmark_plan(rows, manifest_sha, provenance_sha, provenance, assignments_json, decision_json)


def validate_plan(plan: dict, manifest: Path) -> list[dict]:
    rows, manifest_sha, provenance_sha = _verified_rows(manifest)
    if plan.get("purpose") == BENCHMARK_PURPOSE:
        provenance = read_json(manifest_paths(manifest.parent)["provenance"])
        expected = _benchmark_plan(rows, manifest_sha, provenance_sha, provenance,
                                   plan["assignments_json"], plan["annotation_decision_json"])
        if plan != expected:
            raise ValueError("test annotation plan differs from its frozen assignments or decision")
        return rows
    tasks, image_count = _tasks(rows, plan["seed"], plan["image_count"])
    if (plan.get("schema_version") != SCHEMA_VERSION or plan.get("purpose") != "development_pilot"
            or plan.get("split") != "validation" or plan.get("dataset_revision") != REVISION
            or plan.get("manifest_sha256") != manifest_sha or plan.get("provenance_sha256") != provenance_sha
            or plan.get("eligible_images") != image_count or plan.get("tasks") != tasks
            or plan.get("core_variant_types") != list(ann.CORE_VARIANT_TYPES)):
        raise ValueError("pilot plan differs from the frozen manifest, seed, or language tasks")
    return rows


def new_state(plan: dict) -> dict:
    return {"schema_version": SCHEMA_VERSION, "plan_sha256": object_digest(plan), "ledger": ann.new_store(scope=_ledger_scope(plan)),
            "skipped": {}, "meaning_submissions": {}, "receipts": []}


def _ledger_scope(plan: dict) -> dict | None:
    if plan["purpose"] != BENCHMARK_PURPOSE:
        return None
    fields = ("purpose", "split", "manifest_sha256", "assignments_sha256", "annotation_decision_sha256")
    return {**{field: plan[field] for field in fields}, "plan_sha256": object_digest(plan)}


def _validate_state(state: dict, plan: dict, rows: list[dict]) -> None:
    scope = _ledger_scope(plan)
    if (state.get("schema_version") != SCHEMA_VERSION or state.get("plan_sha256") != object_digest(plan)
            or state["ledger"].get("scope") != scope):
        raise ValueError("annotation state is linked to a different frozen plan")
    ledger = ann.validate_store(state["ledger"], rows)
    assignments = {task["task_id"]: task for task in plan["tasks"]}
    drafted = set()
    for candidate in ledger["candidates"]:
        key = candidate["candidate_id"]
        task = assignments.get(key)
        if task is None or any(candidate[field] != task[field] for field in
                               ("qa_id", "image_id", "variant_type", "source_fingerprint")):
            raise ValueError("pilot candidate falls outside its frozen assignment")
        drafted.add(key)
    if state["skipped"].keys() - assignments.keys() or state["skipped"].keys() & drafted:
        raise ValueError("skipped and drafted tasks must be nonoverlapping frozen assignments")
    reviewed = {_review_key(review["variant_id"], review["reviewer_id"]): review for review in ledger["reviews"]}
    variants = {candidate["variant_id"]: candidate for candidate in ledger["candidates"]}
    for key, part in state["meaning_submissions"].items():
        if (key != _review_key(part["variant_id"], part["reviewer_id"])
                or part["variant_id"] not in variants or set(part["judgments"]) != set(MEANING_FIELDS)):
            raise ValueError("first-stage review has invalid provenance")
        if scope and part.get("candidate_sha256") != object_digest(variants[part["variant_id"]]):
            raise ValueError("first-stage review is bound to different candidate wording or provenance")
    for key, review in reviewed.items():
        first = state["meaning_submissions"].get(key)
        if first is None or any(review["judgments"][field] != first["judgments"][field] for field in MEANING_FIELDS):
            raise ValueError("complete review must match its independently submitted first stage")


def _review_key(variant_id: str, actor: str) -> str:
    return object_digest([variant_id, ann._identity(actor)])


def _available(stage: str, actor: str, plan: dict, state: dict, rows: list[dict]) -> list[dict]:
    ledger = state["ledger"]
    if stage == "draft":
        completed = {entry["candidate_id"] for entry in ledger["candidates"]} | state["skipped"].keys()
        return [{**task, "key": task["task_id"]} for task in plan["tasks"] if task["task_id"] not in completed]
    if stage in ("review-meaning", "review-answer"):
        packets = []
        for entry in ann.review_packet(ledger, rows, actor, show_reference=stage == "review-answer"):
            key = _review_key(entry["variant_id"], actor)
            first_stage_submitted = key in state["meaning_submissions"]
            slots_taken = sum(part["variant_id"] == entry["variant_id"] for part in state["meaning_submissions"].values())
            if (first_stage_submitted == (stage == "review-answer")
                    and (stage == "review-answer" or slots_taken < 2)):
                packets.append({**entry, "key": entry["variant_id"],
                                "candidate_sha256": object_digest(ann._candidate(ledger, entry["variant_id"]))})
        return packets
    packets = []
    for entry in ann._latest_candidates(ledger):
        variant_id = entry["variant_id"]
        reviews = ann._reviews(ledger, variant_id)
        authors, reviewers, adjudicators = ann._participants(ledger, entry["candidate_id"])
        decision = ann._adjudication(ledger, variant_id)
        item = {"key": variant_id, "variant_id": variant_id, "qa_id": entry["qa_id"],
                "variant_type": entry["variant_type"], "question": entry["question"],
                "candidate_sha256": object_digest(entry)}
        if stage == "revise" and decision and not decision["approved"] and ann._identity(actor) not in reviewers | adjudicators:
            packets.append({**item, "revision_reason": decision["rationale"]})
        if stage == "adjudicate" and len(reviews) == 2 and decision is None and ann._identity(actor) not in authors | reviewers:
            packets.append({**item, "reviews": [{"judgments": review["judgments"], "notes": review["notes"]} for review in reviews]})
    return packets


def packet(plan: dict, state: dict, manifest: Path, stage: str, actor: str) -> dict:
    if stage not in STAGES or not (isinstance(actor, str) and actor.strip()):
        raise ValueError("choose a supported stage and a nonblank pseudonymous actor ID")
    rows = validate_plan(plan, manifest)
    _validate_state(state, plan, rows)
    row_by_id = {row["qa_id"]: row for row in rows}
    public = []
    for entry in _available(stage, actor, plan, state, rows):
        row = row_by_id[entry["qa_id"]]
        image_path = manifest.resolve().parent / row["image_path"]
        with load_image(row, manifest):
            raw_image = image_path.read_bytes()
        if sha256(raw_image).hexdigest() != row["image_sha256"]:
            raise ValueError(f"image changed during packet export for QA {row['qa_id']}")
        media_type = Image.MIME[row["image_format"]]
        public_entry = {"key": entry["key"], "source_question": row["ques_ha"], "variant_type": entry["variant_type"],
                        "image": f"data:{media_type};base64," + base64.b64encode(raw_image).decode("ascii")}
        for field in ("question", "reviews", "candidate_sha256", "revision_reason"):
            if field in entry:
                public_entry[field] = entry[field]
        if stage != "review-meaning":
            public_entry["reference_answer"] = row["ans_ha"]
        public.append(public_entry)
    return {"schema_version": SCHEMA_VERSION, "stage": stage, "actor_id": actor.strip(),
            "plan_sha256": object_digest(plan), "items": public, "split": plan["split"]}


def write_packet(path: Path, value: dict) -> None:
    template = Path(__file__).with_name("annotation_form.html").read_text(encoding="utf-8")
    # The embedded JSON is inert and must never be able to close its script tag.
    payload = canonical_json(value).replace("<", "\\u003c")
    write_private(path, template.replace("__PACKET_DATA__", payload))


def _exact_fields(entry: dict, allowed: set[str]) -> None:
    if not isinstance(entry, dict) or set(entry) != allowed:
        raise ValueError(f"submission record requires fields: {', '.join(sorted(allowed))}")


def ingest(plan: dict, state: dict, manifest: Path, submission: dict) -> dict:
    rows = validate_plan(plan, manifest)
    _validate_state(state, plan, rows)
    _exact_fields(submission, {"schema_version", "stage", "actor_id", "plan_sha256", "responses"})
    stage, actor = submission["stage"], submission["actor_id"]
    if (stage not in STAGES or not isinstance(actor, str) or not actor.strip()
            or submission["schema_version"] != SCHEMA_VERSION or submission["plan_sha256"] != object_digest(plan)
            or not isinstance(submission["responses"], list) or not submission["responses"]):
        raise ValueError("submission requires nonempty responses for this exact pilot and stage")
    actor = actor.strip()
    digest = object_digest(submission)
    if digest in state["receipts"]:
        raise ValueError("submission was already ingested")
    revised = deepcopy(state)
    ledger = revised["ledger"]
    available = {entry["key"]: entry for entry in _available(stage, actor, plan, revised, rows)}
    row_by_id = {row["qa_id"]: row for row in rows}
    for response in submission["responses"]:
        if not isinstance(response, dict) or not isinstance(response.get("key"), str) or response["key"] not in available:
            raise ValueError("submission contains an unassigned, conflicting, duplicate or outdated item")
        key = response["key"]
        entry = available.pop(key)
        if stage == "draft":
            _exact_fields(response, {"key", "status", "question", "notes"} | (response.keys() & {"origin"}))
            notes = ann._text(response["notes"], "notes")
            if response["status"] == "skipped" and response["question"] == "" and "origin" not in response:
                revised["skipped"][key] = {"actor_id": actor, "reason": notes}
            elif response["status"] == "drafted":
                ann.add_candidate(ledger, row_by_id[entry["qa_id"]], candidate_id=key,
                                  variant_type=entry["variant_type"], question=response["question"],
                                  author_id=actor, origin=response.get("origin", "human"), notes=notes)
            else:
                raise ValueError("draft disposition must be drafted or skipped with a blank question")
            continue
        expected = {"key", "candidate_sha256"}
        if response.get("candidate_sha256") != entry["candidate_sha256"]:
            raise ValueError("received review for a stale or different candidate revision")
        if stage == "revise":
            _exact_fields(response, expected | {"question", "notes"} | (response.keys() & {"origin"}))
            previous = ann._candidate(ledger, key)
            ann.add_candidate(ledger, row_by_id[entry["qa_id"]], candidate_id=previous["candidate_id"],
                              variant_type=entry["variant_type"], question=response["question"], author_id=actor,
                              origin=response.get("origin", previous["origin"]), notes=ann._text(response["notes"], "notes"))
            continue
        if stage == "adjudicate":
            _exact_fields(response, expected | {"approved", "rationale"})
            ann.add_adjudication(ledger, variant_id=key, adjudicator_id=actor, approved=response["approved"],
                                 rationale=response["rationale"])
            continue
        _exact_fields(response, expected | {"judgments", "notes"})
        criteria = MEANING_FIELDS if stage == "review-meaning" else ANSWER_FIELDS
        judgments = response["judgments"]
        if not isinstance(judgments, dict) or set(judgments) != set(criteria) or any(type(x) is not bool for x in judgments.values()):
            raise ValueError("return an explicit true or false judgment on every criterion in this stage")
        notes = ann._text(response["notes"], "notes")
        review_key = _review_key(key, actor)
        if stage == "review-meaning":
            pending = revised["meaning_submissions"]
            if sum(part["variant_id"] == key for part in pending.values()) >= 2:
                raise ValueError("two independent reviewer slots are already assigned for this candidate")
            pending[review_key] = {"variant_id": key, "reviewer_id": actor, "judgments": judgments.copy(), "notes": notes}
            if ledger.get("scope"):
                pending[review_key]["candidate_sha256"] = entry["candidate_sha256"]
        else:
            first = revised["meaning_submissions"][review_key]
            ann.add_review(ledger, variant_id=key, reviewer_id=actor, judgments=first["judgments"] | judgments,
                           notes=f"Meaning stage: {first['notes']}\nAnswer stage: {notes}")
    revised["receipts"].append(digest)
    _validate_state(revised, plan, rows)
    return revised


def status(plan: dict, state: dict, manifest: Path) -> dict:
    rows = validate_plan(plan, manifest)
    _validate_state(state, plan, rows)
    ledger = state["ledger"]
    latest = {entry["candidate_id"]: entry for entry in ann._latest_candidates(ledger)}
    stages = {variant: Counter() for variant in dict.fromkeys(task["variant_type"] for task in plan["tasks"])}
    disagreement = Counter(dict.fromkeys(ann.CRITERIA, 0))
    comparable = 0
    for task in plan["tasks"]:
        entry = latest.get(task["task_id"])
        if entry is None:
            current = "skipped" if task["task_id"] in state["skipped"] else "awaiting_draft"
        else:
            key = entry["variant_id"]
            reviews = ann._reviews(ledger, key)
            decision = ann._adjudication(ledger, key)
            current = ("awaiting_reviews", "partially_reviewed", "awaiting_adjudication")[len(reviews)]
            if decision is not None:
                current = "approved" if decision["approved"] else "rejected"
            if len(reviews) == 2:
                comparable += 1
                for criterion in ann.CRITERIA:
                    disagreement[criterion] += reviews[0]["judgments"][criterion] != reviews[1]["judgments"][criterion]
        stages[task["variant_type"]][current] += 1
    return {"purpose": plan["purpose"], "cohort_images": plan["image_count"], "eligible_images": plan["eligible_images"],
            "coverage_by_type": {key: dict(value) for key, value in stages.items()},
            "first_stage_reviews": len(state["meaning_submissions"]),
            "completed_independent_review_pairs": comparable, "disagreements_by_criterion": dict(disagreement),
            "ledger": ann.annotation_summary(ledger, rows)}


def export_ledger(plan: dict, state: dict, manifest: Path, destination: Path) -> int:
    summary = status(plan, state, manifest)
    active_states = set().union(*(counts for counts in summary["coverage_by_type"].values()))
    if active_states - {"skipped", "rejected", "approved"}:
        raise ValueError("complete all drafts and review dispositions before exporting the ledger")
    rows = validate_plan(plan, manifest)
    approved = ann.approved_variants(state["ledger"], rows)
    if not approved:
        raise ValueError("no human-adjudicated variants are available for inference")
    ann.save_store(destination, state["ledger"], rows)
    return len(approved)
