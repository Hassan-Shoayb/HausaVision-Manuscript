from argparse import Namespace
import json

import pytest

from hausavision.config import object_digest
from hausavision.evaluation import read_jsonl
from hausavision.evidence import json_document
from hausavision.human import blind_review_tasks
from tools import review_answers as review


def save_return(path, packet, assignments):
    keys = ("schema_version", "actor_id", "kind", "stage", "packet_sha256")
    rows = []
    for task, (dispositions, reason_code, notes) in zip(packet["tasks"], assignments):
        rows.append(review.fields(task, review.IDENTITY) | dict(dispositions=dispositions, reason_code=reason_code, notes=notes))
    path.write_bytes(json_document(review.fields(packet, keys) | {"responses": rows}))
    return path


def make_bundle(tmp_path, kind, *, two_author=False):
    images = {"image-a": "data:image/png;base64,unused"}
    if kind == "answer":
        templates = [dict(review_kind=kind, model="qwen", condition="english_image", sample_id="sample",
                          image_id="image-a", question="Fixture question", requested_language="en", answer="1",
                          answer_sha256=object_digest("1"))]
    else:
        templates = [dict(review_kind=kind, model="qwen", baseline_condition="hausa_image", challenger_condition="hausa_variant",
                          baseline_sample_id="base", challenger_sample_id="variant", image_id="image-a",
                          baseline_answer="1", challenger_answer="2", baseline_question="Prompt one", challenger_question="Prompt two",
                          baseline_answer_sha256=object_digest("1"), challenger_answer_sha256=object_digest("2"))]
    public, key = blind_review_tasks(templates, seed=42)
    actors = review.TWO_AUTHORS if two_author else ("reviewer-a", "reviewer-b")
    packets = [review.packet_of(actor, "software fixture", kind, public, images, "first-pass") for actor in actors]
    review.write_jsonl(tmp_path / "public-tasks.jsonl", public)
    review.write_jsonl(tmp_path / "private-key.jsonl", key)
    (tmp_path / "images.json").write_bytes(json_document(images))
    custody = dict(kind=kind, mode="software fixture", reviewers=actors, packet_sha256=[p["packet_sha256"] for p in packets])
    if two_author:
        custody.update(review_method=review.TWO_AUTHOR_METHOD, input_seals=["1" * 64, "2" * 64, "3" * 64],
                       approval_sha256="a" * 64, sample_sha256="b" * 64, coverage={"usable": 1})
    (tmp_path / "custody.json").write_bytes(json_document(custody))
    return packets


def test_routine_answer_review_preserves_indeterminacy_without_a_note(tmp_path):
    packets = make_bundle(tmp_path, "answer")
    judgments = [({"semantic": "correct", "language": "indeterminate"}, "bare_numeral", "")]
    returns = [save_return(tmp_path / f"return-{index}.json", packet, judgments) for index, packet in enumerate(packets)]
    args = Namespace(bundle=tmp_path, returns=returns, adjudicator="adjudicator-c",
                     adjudicated=None, output=tmp_path / "joined.jsonl")
    review.finalize(args)
    (row,) = read_jsonl(args.output)
    assert row["semantic_correct"] is True
    assert row["language_compliant"] is None
    assert row["dispositions"]["language"] == "indeterminate"
    assert row["reason_code"] == "bare_numeral"
    assert row["decision_status"] == "accepted"
    assert len(row["reviews"]) == 2
    report = json.loads(args.output.with_suffix(".agreement.json").read_text())
    assert report["agreement"]["language"]["raw_agreement"] == 1.0
    assert report["agreement"]["language"]["kappa"] is None


def test_disputed_pair_requires_a_third_actor_and_preserves_originals(tmp_path):
    packets = make_bundle(tmp_path, "pair")
    left = save_return(tmp_path / "left.json", packets[0], [({"pair": "equivalent"}, None, "")])
    right = save_return(tmp_path / "right.json", packets[1], [({"pair": "different"}, None, "")])
    args = Namespace(bundle=tmp_path, returns=[left, right], adjudicator="REVIEWER-A",
                     adjudicated=None, output=tmp_path / "joined.jsonl")
    with pytest.raises(ValueError, match="distinct"):
        review.finalize(args)
    args.adjudicator = "adjudicator-c"
    with pytest.raises(ValueError, match="disputed tasks"):
        review.finalize(args)
    *_, packet = review.adjudication_inputs(args)
    args.adjudicated = save_return(tmp_path / "adjudicator.json", packet, [({"pair": "different"}, None, "Distinct quantity")])
    review.finalize(args)
    (row,) = read_jsonl(args.output)
    assert row["semantic_equivalent"] is False
    assert row["adjudicator_id"] == "adjudicator-c"
    assert [entry["judgments"]["semantic_equivalent"] for entry in row["reviews"]] == [True, False]
    report = json.loads(args.output.with_suffix(".agreement.json").read_text())
    assert report["agreement"]["pair"]["raw_agreement"] == 0.0
    assert report["disputed_tasks"] == 1


def test_return_rejects_partial_modified_or_explanation_free_uncertainty(tmp_path):
    packet, _ = make_bundle(tmp_path, "answer")
    path = save_return(tmp_path / "return.json", packet, [])
    with pytest.raises(ValueError, match="1 assignments"):
        review.validated_return(path, packet)
    judgments = [({"semantic": "uncertain", "language": "compliant"}, None, "")]
    save_return(path, packet, judgments)
    with pytest.raises(ValueError, match="require an explanation"):
        review.validated_return(path, packet)
    standalone = json.loads(path.read_text())
    standalone["responses"][0]["review_public_sha256"] = "0" * 64
    path.write_text(json.dumps(standalone))
    with pytest.raises(ValueError, match="mismatched response"):
        review.validated_return(path, packet)


def two_author_fixture(tmp_path):
    packets = make_bundle(tmp_path, "answer", two_author=True)
    returns = [save_return(tmp_path / f"original-{i}.json", packet,
                           [({"semantic": status, "language": "compliant"}, None, "")])
               for i, (packet, status) in enumerate(zip(packets, ("correct", "incorrect")))]
    return Namespace(bundle=tmp_path, returns=returns, output=tmp_path / "audit.json", consensus=None, signoffs=None)


def test_two_author_unresolved_dimension_stays_uncertain_and_replays(tmp_path):
    args = two_author_fixture(tmp_path)
    review.consensus_finalize(args)
    artifact = json.loads(args.output.read_text())
    final, = artifact["result"]["ratings"]
    assert final["resolution"] == "unresolved_without_consensus"
    assert final["dispositions"] == {"semantic": "uncertain", "language": "compliant"}
    assert [row["dispositions"]["semantic"] for row in final["first_pass"]] == ["correct", "incorrect"]
    score = {"model": "qwen", "condition": "english_image", "sample_id": "sample", "status": "ok", "answer": "1",
             "answer_sha256": object_digest("1")}
    anchor = dict(approval_sha256="a" * 64, sample_sha256="b" * 64, seal_sha256s=["1" * 64, "2" * 64, "3" * 64])
    (updated,), index = review.apply_two_author_ratings([score], args.output, **anchor)
    assert updated["semantic_correct"] is None and updated["language_compliant"] is True
    assert set(index) == {("qwen", "english_image", "sample")}
    with pytest.raises(ValueError, match="matching unique"):
        review.apply_two_author_ratings([score | {"answer_sha256": "0" * 64}], args.output, **anchor)
    final["semantic_correct"] = True
    args.output.write_bytes(json_document(artifact))
    with pytest.raises(ValueError, match="artifact changed"):
        review.apply_two_author_ratings([score], args.output, **anchor)


def test_consensus_requires_both_signoffs_and_preserves_undisputed_fields(tmp_path):
    args = two_author_fixture(tmp_path)
    *_, packet = review.two_author_inputs(args.bundle, [path.read_text() for path in args.returns])
    args.consensus = tmp_path / "shared.json"
    save_return(args.consensus, packet, [({"semantic": "correct", "language": "compliant"}, None, "Agreed after discussion")])
    consensus_sha = review.text_sha(args.consensus.read_text())
    args.signoffs = []
    for actor in review.TWO_AUTHORS:
        path = tmp_path / f"{actor}.json"
        path.write_bytes(json_document(dict(schema_version=1, author_id=actor, consensus_sha256=consensus_sha, approved=True)))
        args.signoffs.append(path)
    last = args.signoffs.pop()
    with pytest.raises(ValueError, match="separate signoff"):
        review.consensus_finalize(args)
    args.signoffs.append(last)
    review.consensus_finalize(args)
    artifact = json.loads(args.output.read_text())
    final, = artifact["result"]["ratings"]
    assert final["resolution"] == "two_author_consensus" and final["semantic_correct"] is True
    assert [row["dispositions"]["semantic"] for row in final["first_pass"]] == ["correct", "incorrect"]
    save_return(args.consensus, packet, [({"semantic": "correct", "language": "noncompliant"}, None, "Attempt to change agreement")])
    with pytest.raises(ValueError, match="exact shared consensus return"):
        review.consensus_finalize(args)
    for actor, path in zip(review.TWO_AUTHORS, args.signoffs):
        path.write_bytes(json_document(dict(schema_version=1, author_id=actor,
                                            consensus_sha256=review.text_sha(args.consensus.read_text()), approved=True)))
    with pytest.raises(ValueError, match="cannot overwrite"):
        review.consensus_finalize(args)
