"""Approval gate tests with synthetic candidates and reviewer identities."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hausavision import annotations as ann


ROW = {"dataset_revision": "fixture", "qa_id": 1, "image_id": "fixture-image", "source_split": "test",
       "ques_en": "fixture", "ans_en": "fixture", "ques_ha": "fixture source", "ans_ha": "fixture",
       "image_path": "fixture.img"}
CRITERIA = dict.fromkeys(ann.CRITERIA, True)


class AnnotationTests(unittest.TestCase):
    def test_rejects_copied_duplicate_and_invalid_hooked_forms(self):
        ledger = ann.new_store()
        source = {**ROW, "ques_ha": "Ƙwai ɗaya?", "ques_en": "One egg?"}
        def draft(question, kind="paraphrase", key="fixture"):
            return ann.add_candidate(ledger, source, candidate_id=key, variant_type=kind, question=question,
                                     author_id="drafter", origin="human")

        with self.assertRaisesRegex(ValueError, "must change"):
            draft("  ƙWAI ɗaya!! ")
        with self.assertRaisesRegex(ValueError, "copies the English"):
            draft("ONE EGG?")
        with self.assertRaisesRegex(ValueError, "must isolate"):
            draft("Kwai uku?", "hooked_letter")
        draft("Kwai ɗaya?", "hooked_letter")
        with self.assertRaisesRegex(ValueError, "duplicate candidate"):
            draft("kwai ɗaya.", "orthographic", "second")
        with self.assertRaisesRegex(ValueError, "previous wording"):
            draft("kwai ɗaya.", "hooked_letter")

    def test_role_conflicts_follow_candidate_lineage(self):
        ledger = ann.new_store()
        first = ann.add_candidate(ledger, ROW, candidate_id="fixture", variant_type="paraphrase", question="test version one",
                                  author_id="first-drafter", origin="human")
        for reviewer in ("reviewer-a", "reviewer-b"):
            ann.add_review(ledger, variant_id=first["variant_id"], reviewer_id=reviewer, judgments=CRITERIA, notes="synthetic")
        ann.add_adjudication(ledger, variant_id=first["variant_id"], adjudicator_id="adjudicator", approved=False,
                            rationale="synthetic")
        with self.assertRaisesRegex(ValueError, "cannot draft revisions"):
            ann.add_candidate(ledger, ROW, candidate_id="fixture", variant_type="paraphrase", question="test version two",
                              author_id="REVIEWER-A", origin="human")
        second = ann.add_candidate(ledger, ROW, candidate_id="fixture", variant_type="paraphrase", question="test version two",
                                   author_id="second-drafter", origin="human")
        for actor, reason in (("FIRST-DRAFTER", "authors cannot"), ("ADJUDICATOR", "adjudicators cannot")):
            with self.assertRaisesRegex(ValueError, reason):
                ann.add_review(ledger, variant_id=second["variant_id"], reviewer_id=actor, judgments=CRITERIA, notes="synthetic")
        for reviewer in ("next-a", "next-b"):
            ann.add_review(ledger, variant_id=second["variant_id"], reviewer_id=reviewer, judgments=CRITERIA, notes="synthetic")
        with self.assertRaisesRegex(ValueError, "separate adjudicator"):
            ann.add_adjudication(ledger, variant_id=second["variant_id"], adjudicator_id="reviewer-a", approved=True,
                                 rationale="synthetic")
        self.assertEqual(ann.validate_store(ledger, [ROW]), ledger)

    def test_only_latest_adjudicated_revision_can_enter_evaluation(self):
        ledger = ann.new_store()
        entry = ann.add_candidate(ledger, ROW, candidate_id="fixture", variant_type="paraphrase",
                                  question="synthetic revision one", author_id="author", origin="machine_assisted")
        variant_id = entry["variant_id"]
        self.assertEqual(ann.approved_variants(ledger, [ROW]), [])
        self.assertNotIn("reference_answer", ann.review_packet(ledger, [ROW], "reviewer-a")[0])
        self.assertEqual(ann.review_packet(ledger, [ROW], "author"), [])
        with self.assertRaisesRegex(ValueError, "authors cannot"):
            ann.add_review(ledger, variant_id=variant_id, reviewer_id="author", judgments=CRITERIA, notes="fixture")
        for reviewer in ("reviewer-a", "reviewer-b"):
            ann.add_review(ledger, variant_id=variant_id, reviewer_id=reviewer, judgments=CRITERIA, notes="fixture")
        self.assertEqual(ann.approved_variants(ledger, [ROW]), [])
        with self.assertRaisesRegex(ValueError, "separate adjudicator"):
            ann.add_adjudication(ledger, variant_id=variant_id, adjudicator_id="reviewer-a",
                                approved=True, rationale="fixture")
        ann.add_adjudication(ledger, variant_id=variant_id, adjudicator_id="adjudicator", approved=True,
                            rationale="fixture")
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "annotations-v001.json"
            ann.save_store(path, ledger, [ROW])
            self.assertEqual(ann.load_approved_variants(path, [ROW]), [entry])
            with self.assertRaises(FileExistsError):
                ann.save_store(path, ledger, [ROW])
            with self.assertRaisesRegex(ValueError, "source provenance"):
                ann.load_approved_variants(path, [{**ROW, "image_id": "substitute"}])

        next_revision = ann.add_candidate(ledger, ROW, candidate_id="fixture", variant_type="paraphrase",
                                         question="synthetic revision two", author_id="author", origin="human")
        self.assertEqual(next_revision["revision"], 2)
        self.assertEqual(ann.approved_variants(ledger, [ROW]), [])
        self.assertEqual(ann.annotation_summary(ledger, [ROW])["latest_states"], {"unreviewed": 1})
