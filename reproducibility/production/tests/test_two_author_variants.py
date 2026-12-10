"""Reduced human workflow tests use synthetic QA and people-bound fixture returns only."""

from collections import Counter
from copy import deepcopy
from io import BytesIO
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from hausavision import annotations, data
from hausavision.config import file_digest, object_digest
from hausavision.experiment import confirmatory_comparisons
from hausavision.two_author_variants import AUTHORS, validate_drafts, validate_ledger
from tools import two_author_variants as tool


@pytest.fixture
def reduced_plan(tmp_path, monkeypatch):
    entries = []
    for qa_id in range(20):
        buffer = BytesIO()
        with Image.new("RGB", (2, 2), (qa_id, 100, 200)) as image:
            image.save(buffer, "PNG")
        entries.append(("test", {"qa_id": qa_id, "image": {"path": str(qa_id), "bytes": buffer.getvalue()},
                                 "ques_ha": "Ƙwai nawa?", "ques_en": "How many eggs?",
                                 "ans_ha": "Gwari", "ans_en": "Synthetic response"}))
    monkeypatch.setattr(data, "iter_release_rows", lambda _: iter(entries))
    monkeypatch.setattr(data, "EXPECTED_ROWS", dict(Counter(split for split, _ in entries)))
    manifest = data.prepare_release(tmp_path, tmp_path / "prepared")["candidate"]
    assignments = tmp_path / "assignments.json"
    assignments.write_text(json.dumps([{"qa_id": qa, "variant_type": kind}
                                       for qa in range(20) for kind in ("hooked_letter", "paraphrase")]))
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps({"schema_version": 1, "approved_for_annotation": True, "decision_date": "2000-01-01",
                                    "authors": list(AUTHORS.values()), "protocol_revision": "reduced-v1",
                                    "manifest_sha256": file_digest(manifest), "assignments_sha256": file_digest(assignments),
                                    "prior_exposure": {"assessment": "Synthetic fixture only",
                                                       "near_duplicate_assessment": "Synthetic fixture only",
                                                       "excluded_image_ids": []}}))
    return manifest, assignments, decision


def test_annotation_approval_precedes_manifest_reads(tmp_path):
    assignments = tmp_path / "assignments.json"
    assignments.write_text("[]")
    not_signed = tmp_path / "unsigned.json"
    not_signed.write_text('{"approved_for_annotation": false}')
    with pytest.raises(ValueError, match="approval"):
        tool.build_plan(tmp_path / "manifest-does-not-exist.jsonl", assignments, not_signed)


def test_reduced_comparisons_keep_paraphrase_lexical_only():
    values = {"conditions": ["english_image", "hausa_image", "hausa_variant"],
              "variant_types": ["orthographic", "paraphrase"]}
    items = [SimpleNamespace(variant={"variant_type": kind}) for kind in values["variant_types"]]
    plan = SimpleNamespace(config=SimpleNamespace(values=values), items=items)
    assert confirmatory_comparisons(plan)[-1]["semantic"] is True
    values["variant_review"] = "two_author_exploratory"
    assert "semantic" not in confirmatory_comparisons(plan)[-1]


def test_separate_cross_checks_and_unchanged_consensus(reduced_plan, tmp_path):
    manifest, assignments, decision = reduced_plan
    plan, rows = tool.build_plan(manifest, assignments, decision)
    packets = tool.packets(plan, rows, "draft")
    assert all(len(packet["items"]) == 20 for packet in packets.values())
    assert {actor: Counter(item["variant_type"] for item in packet["items"]) for actor, packet in packets.items()} == {
        actor: {"paraphrase": 10, "hooked_letter": 10} for actor in AUTHORS}
    tool.render(tmp_path, manifest, rows, packets)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    reopened, reopened_rows = tool.open_plan(tmp_path, manifest)
    assert reopened == plan and reopened_rows == rows
    for actor in AUTHORS:
        assert (tmp_path / f"draft-{actor}.html").stat().st_mode & 0o777 == 0o600
    drafts = [{"task_id": task["task_id"], "actor": task["drafter"], "task_sha256": object_digest(task), "disposition": "drafted",
               "question": "Kwai nawa?" if task["variant_type"] == "hooked_letter" else "Adadin ƙwai nawa ne?",
               "origin": "human", "notes": ""} for task in plan["tasks"]]
    candidates = validate_drafts(plan["tasks"], rows, drafts)
    cross_checks = tool.packets(plan, rows, "review", candidates)
    checked_actors = {item["task_id"]: actor for actor, packet in cross_checks.items() for item in packet["items"]}
    assert all(checked_actors[draft["task_id"]] != draft["actor"] for draft in drafts)
    reviews = [{"task_id": key, "actor": checked_actors[key], "candidate_sha256": object_digest(candidate),
                "judgments": dict.fromkeys(annotations.CRITERIA, "yes"), "notes": ""} for key, candidate in candidates.items()]
    reviews[0]["judgments"]["same_meaning"] = "uncertain"
    reviews[0]["notes"] = "Synthetic concern for testing"
    returns = []
    for actor, packet in cross_checks.items():
        path = tmp_path / f"synthetic-return-{actor}.json"
        metadata = {key: packet[key] for key in ("schema_version", "stage", "actor", "packet_sha256")}
        path.write_text(json.dumps(metadata | {"responses": [review for review in reviews if review["actor"] == actor]}))
        returns.append(path)
    assert tool.collect(returns, cross_checks) == sorted(reviews, key=lambda row: (row["task_id"], row["actor"]))
    with pytest.raises(ValueError, match="Missing a named author"):
        tool.collect(returns[:1], cross_checks)
    ledger = {"schema_version": 1, "scope": plan["scope"], "tasks": plan["tasks"], "drafts": drafts,
              "cross_reviews": reviews, "consensus": []}
    manifest_sha = file_digest(manifest)
    approved, counts = validate_ledger(ledger, rows.values(), manifest_sha)
    assert len(approved) == 39 and counts["orthography"]["uncertain"] == 1
    disputed = reviews[0]
    consensus = [{"task_id": disputed["task_id"], "actor": actor, "candidate_sha256": disputed["candidate_sha256"],
                  "review_sha256": object_digest(disputed), "disposition": "accepted", "notes": "Synthetic agreement"}
                 for actor in AUTHORS]
    ledger["consensus"] = consensus
    assert len(validate_ledger(ledger, rows.values(), manifest_sha)[0]) == 40
    tampered = deepcopy(ledger)
    tampered["cross_reviews"][0]["actor"] = drafts[0]["actor"]
    with pytest.raises(ValueError, match="Cross-author"):
        validate_ledger(tampered, rows.values(), manifest_sha)
    tampered = deepcopy(ledger)
    tampered["consensus"][0]["candidate_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="exact draft"):
        validate_ledger(tampered, rows.values(), manifest_sha)
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="test annotation ledger"):
        annotations.load_approved_variants(path, rows.values(), confirmatory_manifest_sha256=manifest_sha)
    assert len(annotations.load_approved_variants(path, rows.values(), confirmatory_manifest_sha256=manifest_sha,
                                                 review_protocol="two_author_exploratory")) == 40
