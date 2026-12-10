"""End-to-end annotation stages with synthetic software fixtures only."""

import base64
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from hausavision import annotation_pilot as pilot, annotations, data


def records():
    for qa_id, split, color in [(1, "train", "black"), (2, "validation", "white"),
                                (3, "validation", "blue"), (4, "test", "red")]:
        image = BytesIO()
        with Image.new("RGB", (2, 2), color) as canvas:
            canvas.save(image, "PNG")
        yield split, {"qa_id": qa_id, "image": {"path": str(qa_id), "bytes": image.getvalue()},
                      "ques_ha": "Ƙwai ɗaya?" if qa_id == 2 else "Wannan wasa ne?", "ans_ha": "synthetic reference",
                      "ques_en": "synthetic English question", "ans_en": "synthetic English answer"}


def answers(packet, *responses):
    return {**{field: packet[field] for field in ("stage", "actor_id", "schema_version", "plan_sha256")},
            "responses": list(responses)}


class AnnotationPilotTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        entries = list(records())
        with patch.multiple(data, iter_release_rows=lambda _: iter(entries),
                            EXPECTED_ROWS=dict(Counter(split for split, _ in entries))):
            self.manifest = data.prepare_release(self.root, self.root / "prepared")["candidate"]
        self.plan = pilot.build_plan(self.manifest, seed=42, count=2)
        self.state = pilot.new_state(self.plan)

    def packet(self, stage, actor):
        return pilot.packet(self.plan, self.state, self.manifest, stage, actor)

    def ingest(self, packet, *responses):
        self.state = pilot.ingest(self.plan, self.state, self.manifest, answers(packet, *responses))

    def test_actual_stage_gates_and_exact_packet_payload(self):
        draft = self.packet("draft", "drafter")
        self.assertEqual({task["qa_id"] for task in self.plan["tasks"]}, {2, 3})
        self.assertEqual(len({task["image_id"] for task in self.plan["tasks"]}), 2)
        self.assertEqual(len(draft["items"]), 4)
        raw_by_id = {row["qa_id"]: row["image_sha256"] for row in data.load_manifest(self.manifest)}
        for task, item in zip(self.plan["tasks"], draft["items"], strict=True):
            prefix, payload = item["image"].split(",", 1)
            self.assertEqual(prefix, "data:image/png;base64")
            self.assertEqual(sha256(base64.b64decode(payload)).hexdigest(), raw_by_id[task["qa_id"]])
        path = self.root / "draft.html"
        pilot.write_packet(path, draft)
        self.assertEqual(S_IMODE(path.stat().st_mode), 0o600)
        with self.assertRaises(FileExistsError):
            pilot.write_packet(path, draft)
        self.assertIn("synthetic reference", path.read_text())
        self.assertEqual(self.packet("review-answer", "r1")["items"], [])
        key = draft["items"][0]["key"]
        responses = [{"key": key, "status": "drafted", "question": "Synthetic candidate phrasing", "notes": "fixture"}]
        responses += [{"key": item["key"], "status": "skipped", "question": "", "notes": "fixture"}
                      for item in draft["items"][1:]]
        self.ingest(draft, *responses)
        self.assertEqual(self.packet("review-meaning", "DRAFTER")["items"], [])
        self.assertEqual(self.packet("adjudicate", "third")["items"], [])
        with self.assertRaisesRegex(ValueError, "complete all"):
            pilot.export_ledger(self.plan, self.state, self.manifest, self.root / "premature.json")
        for reviewer in ("r1", "r2"):
            meaning = self.packet("review-meaning", reviewer)
            item = meaning["items"][0]
            self.assertNotIn("reference_answer", item)
            self.assertNotIn("reviews", item)
            response = {"key": item["key"], "candidate_sha256": item["candidate_sha256"], "notes": "fixture",
                        "judgments": dict.fromkeys(pilot.MEANING_FIELDS, True)}
            with self.assertRaisesRegex(ValueError, "stale"):
                self.ingest(meaning, {**response, "candidate_sha256": "changed"})
            self.ingest(meaning, response)
            answer = self.packet("review-answer", reviewer)
            self.assertEqual(answer["items"][0]["reference_answer"], "synthetic reference")
            self.ingest(answer, {**response, "judgments": dict.fromkeys(pilot.ANSWER_FIELDS, True)})
        self.assertEqual(self.packet("adjudicate", "R1")["items"], [])
        adjudication = self.packet("adjudicate", "third")
        item = adjudication["items"][0]
        self.assertEqual(len(item["reviews"]), 2)
        self.ingest(adjudication, {"key": item["key"], "candidate_sha256": item["candidate_sha256"],
                                   "approved": True, "rationale": "synthetic test"})
        export = self.root / "ledger.json"
        self.assertEqual(pilot.export_ledger(self.plan, self.state, self.manifest, export), 1)
        self.assertEqual(annotations.load_approved_variants(export, data.load_manifest(self.manifest))[0]["variant_id"], f"{key}@1")
        summary = pilot.status(self.plan, self.state, self.manifest)
        self.assertEqual(summary["completed_independent_review_pairs"], 1)
        self.assertEqual(summary["ledger"]["latest_states"], {"approved": 1})

    def test_pilot_rejects_stale_plan_and_official_manifest(self):
        bad_plan = deepcopy(self.plan)
        bad_plan["tasks"][0]["qa_id"] = 4
        with self.assertRaisesRegex(ValueError, "differs from the frozen"):
            pilot.packet(bad_plan, self.state, self.manifest, "draft", "drafter")
        official = self.manifest.with_name("official.jsonl")
        # Tamper only a synthetic fixture so the official bytes diverge from the frozen digest.
        official.write_bytes(b"\n".join(official.read_bytes().splitlines()[:-1]) + b"\n")
        with self.assertRaisesRegex(ValueError, "checksum-matched"):
            pilot.build_plan(official, count=2)

    def test_test_annotation_requires_frozen_author_assignments_and_scopes_export(self):
        def build(qa_id, *, approved=True, stale=False):
            assignments = json.dumps([{"qa_id": qa_id, "variant_type": "paraphrase"}])
            decision = {"schema_version": 1, "approved_for_annotation": approved, "decision_date": "2000-01-01",
                        "authors": ["Synthetic fixture author"], "protocol_revision": "fixture",
                        "manifest_sha256": sha256(self.manifest.read_bytes()).hexdigest(),
                        "assignments_sha256": "0" * 64 if stale else sha256(assignments.encode()).hexdigest(),
                        "prior_exposure": {"assessment": "Fixture only", "near_duplicate_assessment": "Fixture only",
                                           "excluded_image_ids": []}}
            return pilot.build_benchmark_plan(self.manifest, assignments, json.dumps(decision))

        with self.assertRaisesRegex(ValueError, "dated author decision"):
            build(4, approved=False)
        with self.assertRaisesRegex(ValueError, "dated author decision"):
            build(4, stale=True)
        with self.assertRaisesRegex(ValueError, "eligible test QA"):
            build(2)
        self.plan = build(4)
        self.state = pilot.new_state(self.plan)
        draft = self.packet("draft", "drafter")
        self.assertEqual(draft["split"], "test")
        self.assertEqual(len(draft["items"]), 1)
        entry = draft["items"][0]
        self.ingest(draft, {"key": entry["key"], "status": "drafted", "question": "Synthetic test variant",
                            "notes": "fixture", "origin": "machine_assisted"})
        for reviewer in ("r1", "r2"):
            meaning = self.packet("review-meaning", reviewer)
            item = meaning["items"][0]
            base = {"key": item["key"], "candidate_sha256": item["candidate_sha256"], "notes": "fixture"}
            self.ingest(meaning, {**base, "judgments": dict.fromkeys(pilot.MEANING_FIELDS, True)})
            self.ingest(self.packet("review-answer", reviewer), {**base, "judgments": dict.fromkeys(pilot.ANSWER_FIELDS, True)})
        adjudication = self.packet("adjudicate", "third")
        self.ingest(adjudication, {"key": item["key"], "candidate_sha256": item["candidate_sha256"],
                                   "approved": True, "rationale": "fixture"})
        destination = self.root / "test-ledger.json"
        self.assertEqual(pilot.export_ledger(self.plan, self.state, self.manifest, destination), 1)
        rows = data.load_manifest(self.manifest)
        ledger = pilot.read_json(destination)
        self.assertEqual(ledger["scope"]["assignments_sha256"], self.plan["assignments_sha256"])
        self.assertEqual(annotations.load_approved_variants(
            destination, rows, confirmatory_manifest_sha256=self.plan["manifest_sha256"],
        )[0]["origin"], "machine_assisted")
        with self.assertRaisesRegex(ValueError, "test annotation ledger bound"):
            annotations.load_approved_variants(destination, rows, confirmatory_manifest_sha256="0" * 64)
        legacy = self.root / "legacy.json"
        pilot.write_json(legacy, {field: value for field, value in ledger.items() if field != "scope"})
        with self.assertRaisesRegex(ValueError, "test annotation ledger bound"):
            annotations.load_approved_variants(legacy, rows, confirmatory_manifest_sha256=self.plan["manifest_sha256"])
        tampered = self.root / "tampered.json"
        ledger["candidates"][0]["question"] = "Edited synthetic wording after review"
        pilot.write_json(tampered, ledger)
        with self.assertRaisesRegex(ValueError, "bound to different candidate wording"):
            annotations.load_approved_variants(tampered, rows, confirmatory_manifest_sha256=self.plan["manifest_sha256"])

    def test_rejected_revision_needs_fresh_review(self):
        draft = self.packet("draft", "drafter")
        task = draft["items"][0]["key"]
        self.ingest(draft, {"key": task, "status": "drafted", "question": "Synthetic initial version", "notes": "fixture"})
        for reviewer in ("r1", "r2"):
            meaning = self.packet("review-meaning", reviewer)
            item = meaning["items"][0]
            shared = {"key": item["key"], "candidate_sha256": item["candidate_sha256"], "notes": "fixture"}
            self.ingest(meaning, {**shared, "judgments": {"same_meaning": False, "natural_for_variant_type": True}})
            answer = self.packet("review-answer", reviewer)
            self.ingest(answer, {**shared, "judgments": dict.fromkeys(pilot.ANSWER_FIELDS, True)})
        decision = self.packet("adjudicate", "third")
        first = decision["items"][0]
        response = {"key": first["key"], "candidate_sha256": first["candidate_sha256"], "rationale": "fixture"}
        with self.assertRaisesRegex(ValueError, "unanimous rejection"):
            self.ingest(decision, {**response, "approved": True})
        self.ingest(decision, {**response, "approved": False})
        self.assertEqual(self.packet("revise", "r1")["items"], [])
        revision = self.packet("revise", "drafter")
        self.assertEqual(revision["items"][0]["revision_reason"], "fixture")
        self.ingest(revision, {"key": first["key"], "candidate_sha256": first["candidate_sha256"],
                               "question": "Synthetic revised version", "notes": "fixture"})
        self.assertEqual(self.packet("review-answer", "r1")["items"], [])
        self.assertEqual(self.packet("review-meaning", "r1")["items"][0]["key"], f"{task}@2")
        self.assertEqual(self.packet("adjudicate", "third")["items"], [])
