#!/usr/bin/env python3
"""Export offline blinded answer review and reconcile independent returns."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from unicodedata import normalize

from hausavision.config import file_digest, object_digest
from hausavision.data import load_image, load_manifest
from hausavision.evaluation import (ANSWER_REVIEW_KEYS, REVIEW_BINDING_FIELDS, evaluate_predictions, pair_scores,
                                    read_jsonl, verify_review_binding)
from hausavision.evidence import json_document, publish_once, verify_run
from hausavision.human import answer_rating_templates, attach_review_keys, blind_review_tasks, cohens_kappa, pair_rating_templates
from hausavision.pilot_revision import verify_pilot_inputs

SCHEMA = 1
IDENTITY = ("task_id", "review_kind", *REVIEW_BINDING_FIELDS)
CHOICES = {
    "answer": {"semantic": ("correct", "incorrect", "uncertain"),
               "language": ("compliant", "noncompliant", "indeterminate", "uncertain")},
    "pair": {"pair": ("equivalent", "different", "uninterpretable", "uncertain")},
}
NEUTRAL_REASONS = ("bare_numeral", "shared_name", "verbatim_transcription", "other")
BASELINES = ("english_image", "hausa_image")
TWO_AUTHORS = ("hassan-shaibu", "jibrin-abdullahi-dallatu")
TWO_AUTHOR_METHOD = "blinded_two_author_consensus"
REDUCED_PROTOCOL = "reduced-v1"


def parse_json(text, source):
    def unique_fields(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {source}")
        return result

    return json.loads(text, object_pairs_hook=unique_fields)


def read_json(path):
    return parse_json(path.read_text(encoding="utf-8"), path)


def write_jsonl(path, rows):
    publish_once(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))


def fields(row, keys):
    return {key: row[key] for key in keys}


def actor_key(value):
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError("Reviewer IDs must be nonempty, unpadded pseudonyms")
    return normalize("NFKC", value).casefold()


def manifest_and_predictions(args):
    if args.confirmatory:
        if args.decision is None or args.seals is None or len(args.predictions) != 3:
            raise ValueError("Provide the exact author decision and three independently recorded seals before preparing reviews")
        runs = [verify_run(path, seal_sha256=seal) for path, seal in zip(args.predictions, args.seals, strict=True)]
    else:
        if args.seals is not None:
            raise ValueError("Use --seals for three confirmatory runs")
        runs = [run for _, run, _ in verify_pilot_inputs(args.predictions, args.qwen_v1_bundle, args.qwen_v1_seal)]
    snapshots = [run.manifest["snapshot"] for run in runs]
    mode = "confirmatory" if args.confirmatory else "development"
    models = {snap["model"] for snap in snapshots}
    if len(models) != len(snapshots) or any(
        snap["configuration"]["mode"] != mode for snap in snapshots
    ):
        raise ValueError("Runs must use separate checkpoints and match the selected mode")
    if args.confirmatory:
        approvals = {snap["approval"]["sha256"] for snap in snapshots}
        if (len(approvals) != 1 or models != {"qwen", "gemma", "internvl"} or args.decision is None
                or file_digest(args.decision) != snapshots[0]["approval"]["snapshot"]["decision_record_sha256"]):
            raise ValueError("Provide all three approved runs and their exact frozen author decision")
        decision = read_json(args.decision)
        if args.two_author != (decision.get("protocol_revision") == REDUCED_PROTOCOL):
            raise ValueError("The two-author audit requires the exact reduced-v1 production decision and --two-author")
        if args.kind == "answer" and (args.sample is None or
                decision.get("answer_audit_sha256") != file_digest(args.sample)):
            raise ValueError("The answer sample must match answer_audit_sha256 in the sealed author decision")
    elif any(snap["configuration"]["split"] != "validation" for snap in snapshots):
        raise ValueError("Calibration requires validation-only development evidence")
    manifest_hash = file_digest(args.manifest)
    if any(snap["study"]["inputs"]["manifest"] != manifest_hash for snap in snapshots):
        raise ValueError("Runs must match the exact image manifest")
    scores = evaluate_predictions([row for run in runs for row in run.records], confirmatory=args.confirmatory)
    return manifest_hash, snapshots, scores, [run.summary["seal_sha256"] for run in runs]


def review_templates(kind, scores, selection, confirmatory):
    if kind == "answer":
        baseline = [row for row in scores if row["condition"] in BASELINES]
        qa_ids = {row["qa_id"] for row in baseline} if selection is None else set(selection)
        chosen = [row for row in baseline if row["qa_id"] in qa_ids]
        models = {row["model"] for row in scores}
        if {(row["qa_id"], row["model"], row["condition"]) for row in chosen} != {
            (qa_id, model, condition) for qa_id in qa_ids for model in models for condition in BASELINES
        }:
            raise ValueError("Review sample does not match every planned model and baseline condition")
        image_groups = {row["qa_id"]: row["image_id"] for row in chosen}
        if len(set(image_groups.values())) != len(qa_ids):
            raise ValueError("The answer sample must use at most one QA per image")
        usable = [row for row in chosen if row["status"] == "ok" and row["answer"].strip()]
        templates = answer_rating_templates(usable)
        counts = Counter("inference_unavailable" if row["status"] != "ok" else
                         "usable" if row["answer"].strip() else "empty_answer" for row in chosen)
    else:
        pairs = [pair for model in sorted({row["model"] for row in scores}) for pair in pair_scores(
            scores, model, "hausa_image", "hausa_variant", confirmatory=confirmatory, variant_type="paraphrase",
        ) if pair["validated"]]
        templates = pair_rating_templates(pairs)
        counts = Counter("usable" if pair["semantic_review_status"] == "unreviewed" else
                         pair["semantic_review_status"] for pair in pairs)
    if not templates:
        raise ValueError("No usable eligible tasks for this review kind")
    return templates, dict(sorted(counts.items()))


def render(path, packet):
    template = Path(__file__).with_name("answer_review.html").read_text(encoding="utf-8")
    payload = json.dumps(packet, ensure_ascii=False).replace("<", "\\u003c")
    publish_once(path, template.replace("__REVIEW_PACKET__", payload).encode("utf-8"))


def packet_of(actor, mode, kind, rows, images, stage):
    packet = dict(schema_version=SCHEMA, actor_id=actor, mode=mode, kind=kind, stage=stage, tasks=rows, images=images)
    return packet | {"packet_sha256": object_digest(packet)}


def prepare(args):
    reviewers = (args.reviewer_a, args.reviewer_b)
    if len(set(map(actor_key, reviewers))) != 2:
        raise ValueError("Two distinct first-pass reviewer IDs are required")
    if args.two_author and (not args.confirmatory or args.kind != "answer" or set(reviewers) != set(TWO_AUTHORS)):
        raise ValueError("Reduced-v1 requires the baseline answer audit and the two designated author IDs")
    if args.sample is not None and args.kind == "pair":
        raise ValueError("Paraphrase equivalence uses all eligible jointly usable pairs")
    manifest_hash, snapshots, scores, seals = manifest_and_predictions(args)
    selection = read_json(args.sample) if args.sample is not None else None
    if selection is not None and (not isinstance(selection, list) or not selection or
                                 any(type(qa) is not int for qa in selection) or len(set(selection)) != len(selection)):
        raise ValueError("Provide a nonempty JSON array of distinct integer QA IDs")
    if args.two_author and (selection is None or len(selection) != 20):
        raise ValueError("Reduced-v1 requires exactly 20 frozen QA IDs, one per image")
    templates, coverage = review_templates(args.kind, scores, selection, args.confirmatory)
    tasks, key = blind_review_tasks(templates, seed=args.seed)
    by_image = {row["image_id"]: row for row in load_manifest(args.manifest)}
    if not args.confirmatory and (not by_image or {row["split"] for row in by_image.values()} != {"validation"}):
        raise ValueError("Calibration requires a validation-only manifest")
    images = {}
    for image_id in sorted({task["image_id"] for task in tasks}):
        row = by_image[image_id]
        expected_split = "test" if args.confirmatory else "validation"
        if row["split"] != expected_split or row["source_split"] != expected_split:
            raise ValueError("Image is outside the planned review split")
        with load_image(row, args.manifest) as image:
            buffer = BytesIO()
            image.save(buffer, format="PNG")
        images[image_id] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    if manifest_hash != file_digest(args.manifest):
        raise ValueError("Image manifest changed during preparation")
    bundle = args.output_dir
    bundle.mkdir(parents=True, mode=0o700)
    mode = "confirmatory" if args.confirmatory else "development calibration"
    if args.two_author:
        mode = "exploratory two-author audit"
    packets = [packet_of(actor, mode, args.kind, tasks, images, "first-pass") for actor in reviewers]
    write_jsonl(bundle / "public-tasks.jsonl", tasks)
    write_jsonl(bundle / "private-key.jsonl", key)
    publish_once(bundle / "images.json", json_document(images))
    custody = {"kind": args.kind, "mode": mode, "reviewers": reviewers, "manifest_sha256": manifest_hash,
               "planned": sum(coverage.values()), "coverage": coverage, "seed": args.seed,
               "packet_sha256": [packet["packet_sha256"] for packet in packets],
               "approval_sha256": snapshots[0]["approval"]["sha256"] if args.confirmatory else None,
               "sample_sha256": file_digest(args.sample) if args.sample is not None else None,
               "input_seals": seals}
    if args.two_author:
        custody["review_method"] = TWO_AUTHOR_METHOD
    publish_once(bundle / "custody.json", json_document(custody))
    for label, packet in zip(("a", "b"), packets, strict=True):
        render(bundle / f"reviewer-{label}.html", packet)
    print(json.dumps(custody, indent=2))


def validated_return(path, packet):
    return validate_return_record(read_json(path), packet, source=path)


def validate_return_record(payload, packet, *, source, require_all=True):
    required = {"schema_version", "actor_id", "kind", "stage", "packet_sha256", "responses"}
    if not isinstance(payload, dict) or set(payload) != required or any(
        payload[key] != packet[key] for key in required - {"responses"}
    ) or not isinstance(payload["responses"], list):
        raise ValueError(f"Return is not from the assigned offline packet: {source}")
    tasks = {task["task_id"]: task for task in packet["tasks"]}
    kind = packet["kind"]
    validated = {}
    row_fields = {*IDENTITY, "dispositions", "reason_code", "notes"}
    for row in payload["responses"]:
        if not isinstance(row, dict) or set(row) != row_fields or not isinstance(row["task_id"], str):
            raise ValueError("Review return has invalid or incomplete response fields")
        task = tasks.get(row["task_id"])
        if task is None or row["task_id"] in validated or fields(row, IDENTITY) != fields(task, IDENTITY):
            raise ValueError("Review return includes an unknown, duplicate or mismatched response")
        values, code = row["dispositions"], row["reason_code"]
        if not isinstance(values, dict) or set(values) != set(CHOICES[kind]) or any(
            values[field] not in allowed for field, allowed in CHOICES[kind].items()
        ) or not isinstance(row["notes"], str):
            raise ValueError("Review return needs one explicit choice per judgment field")
        neutral = values.get("language") == "indeterminate"
        if (neutral and code not in NEUTRAL_REASONS) or (not neutral and code is not None):
            raise ValueError("Language-indeterminate responses require a reason category")
        if (code == "other" or packet["stage"] in {"adjudication", "consensus"} or
                set(values.values()) & {"uncertain", "uninterpretable"}) and not row["notes"].strip():
            raise ValueError("Uncertain, unusual and adjudicated choices require an explanation")
        validated[row["task_id"]] = row
    if require_all and (missing := tasks.keys() - validated.keys()):
        raise ValueError(f"{packet['actor_id']} still has {len(missing)} assignments without a submitted choice")
    return validated


def locked_review_bundle(bundle):
    custody = read_json(bundle / "custody.json")
    tasks = read_jsonl(bundle / "public-tasks.jsonl")
    key = read_jsonl(bundle / "private-key.jsonl")
    images = read_json(bundle / "images.json")
    attach_review_keys([], key, public_tasks=tasks)
    packets = [packet_of(actor, custody["mode"], custody["kind"], tasks, images, "first-pass")
               for actor in custody["reviewers"]]
    if [packet["packet_sha256"] for packet in packets] != custody["packet_sha256"]:
        raise ValueError("Offline task, image or custody packet changed")
    return custody, tasks, key, images, packets


def find_disputes(tasks, first, second):
    disputes = []
    for task in tasks:
        task_id = task["task_id"]
        left, right = first[task_id], second[task_id]
        if fields(left, ("dispositions", "reason_code")) != fields(right, ("dispositions", "reason_code")):
            comparisons = [fields(row, ("dispositions", "reason_code", "notes")) for row in (left, right)]
            disputes.append(task | {"reviews": comparisons})
    return disputes


def adjudication_inputs(args):
    custody, tasks, key, images, packets = locked_review_bundle(args.bundle)
    if custody.get("review_method") == TWO_AUTHOR_METHOD:
        raise ValueError("Use consensus-packet and consensus-finalize on an exploratory two-author bundle")
    if actor_key(args.adjudicator) in {actor_key(actor) for actor in custody["reviewers"]}:
        raise ValueError("Adjudicator must be distinct from both first-pass reviewers")
    first, second = [validated_return(path, packet) for path, packet in zip(args.returns, packets, strict=True)]
    disputes = find_disputes(tasks, first, second)
    adjudication = packet_of(args.adjudicator, custody["mode"], custody["kind"], disputes,
                             {task["image_id"]: images[task["image_id"]] for task in disputes}, "adjudication")
    adjudication_binds = [file_digest(path) for path in args.returns]
    original_packet = {k: v for k, v in adjudication.items() if k != "packet_sha256"}
    adjudication = original_packet | {"packet_sha256": object_digest(original_packet | {"return_hashes": adjudication_binds})}
    return tasks, key, custody["reviewers"], first, second, adjudication


def adjudicate(args):
    _, _, _, _, _, packet = adjudication_inputs(args)
    if packet["tasks"]:
        render(args.output, packet)
    print(f"{len(packet['tasks'])} disputed tasks require adjudication.")


def judgments(row):
    choices = row["dispositions"]
    if "pair" in choices:
        return {"semantic_equivalent": {"equivalent": True, "different": False}.get(choices["pair"])}
    return {"semantic_correct": {"correct": True, "incorrect": False}.get(choices["semantic"]),
            "language_compliant": {"compliant": True, "noncompliant": False}.get(choices["language"])}


def finalize(args):
    tasks, keys, reviewers, first, second, packet = adjudication_inputs(args)
    if bool(packet["tasks"]) != bool(args.adjudicated):
        raise ValueError("Provide an adjudicator return exactly when disputed tasks exist")
    resolved = validated_return(args.adjudicated, packet) if args.adjudicated else {}
    decisions = []
    for task in tasks:
        task_id = task["task_id"]
        replies = (first[task_id], second[task_id])
        adjudicated = task_id in resolved
        outcome = resolved[task_id] if adjudicated else replies[0]
        status = "adjudicated" if adjudicated else "accepted"
        pair = outcome["dispositions"].get("pair")
        if pair in {"uncertain", "uninterpretable"}:
            status = "unresolved" if pair == "uncertain" else "uninterpretable"
        final = fields(outcome, (*IDENTITY, "dispositions", "reason_code", "notes")) | judgments(outcome)
        final.update(decision_status=status, reviewer_ids=reviewers, reviews=[
            reply | {"judgments": judgments(reply), "reviewer_id": actor}
            for reply, actor in zip(replies, reviewers, strict=True)
        ])
        if adjudicated:
            final.update(adjudicator_id=args.adjudicator, decision_reason=outcome["notes"].strip())
        elif status in {"unresolved", "uninterpretable"}:
            final["decision_reason"] = "\n".join(reply["notes"].strip() for reply in replies)
        decisions.append(final)
    joined = attach_review_keys(decisions, keys, public_tasks=tasks)
    agreement_path = args.output.with_suffix(".agreement.json")
    if args.output.exists() or agreement_path.exists():
        raise ValueError("Use new private paths for joined ratings and first-pass agreement")
    write_jsonl(args.output, joined)
    agreement = {dimension: cohens_kappa(
        (first[task_id]["dispositions"][dimension], second[task_id]["dispositions"][dimension])
        for task_id in first
    ) for dimension in CHOICES[packet["kind"]]}
    publish_once(agreement_path, json_document({"scope": "independent first pass before adjudication",
                    "agreement": agreement, "disputed_tasks": len(packet["tasks"]),
                    "return_sha256": [file_digest(path) for path in args.returns],
                    "joined_ratings_sha256": file_digest(args.output)}))
    print(f"Joined {len(decisions)} decisions and preserved both first-pass reviews for each.")


def two_author_inputs(bundle, first_returns):
    custody, tasks, keys, images, packets = locked_review_bundle(bundle)
    reviewers = custody["reviewers"]
    if (custody.get("review_method") != TWO_AUTHOR_METHOD or custody["kind"] != "answer"
            or len(reviewers) != 2 or set(reviewers) != set(TWO_AUTHORS)):
        raise ValueError("Use the reduced-v1 bundle for the two designated authors")
    first, second = [validate_return_record(parse_json(raw, label), packet, source=label)
                     for raw, label, packet in zip(first_returns, reviewers, packets, strict=True)]
    disputes = find_disputes(tasks, first, second)
    packet = packet_of(" + ".join(reviewers), custody["mode"], "answer", disputes,
                       {task["image_id"]: images[task["image_id"]] for task in disputes}, "consensus")
    unsigned = {key: value for key, value in packet.items() if key != "packet_sha256"}
    packet["packet_sha256"] = object_digest(unsigned | {"first_return_sha256s": [text_sha(raw) for raw in first_returns]})
    return custody, keys, first, second, packet


def text_sha(text):
    return sha256(text.encode("utf-8")).hexdigest()


def consensus_packet(args):
    first_returns = [path.read_bytes().decode("utf-8") for path in args.returns]
    *_, packet = two_author_inputs(args.bundle, first_returns)
    if packet["tasks"]:
        render(args.output, packet)
    print(f"{len(packet['tasks'])} disputed answers. Discuss blinded items together or leave them uncertain.")


def read_consensus(packet, consensus_return, signoffs):
    if consensus_return is None:
        if signoffs:
            raise ValueError("Consensus signoffs need the exact shared consensus return")
        return {}
    expected = text_sha(consensus_return)
    authors = set()
    for raw in signoffs:
        claim = parse_json(raw, "consensus signoff")
        if (not isinstance(claim, dict) or claim.keys() != {"schema_version", "author_id", "consensus_sha256", "approved"}
                or type(claim["schema_version"]) is not int or claim["schema_version"] != 1
                or claim["author_id"] not in TWO_AUTHORS or claim["author_id"] in authors
                or claim["consensus_sha256"] != expected or claim["approved"] is not True):
            raise ValueError("Each author must separately approve the exact shared consensus return SHA-256")
        authors.add(claim["author_id"])
    if authors != set(TWO_AUTHORS):
        raise ValueError("Genuine consensus requires a separate signoff from each designated author")
    return validate_return_record(parse_json(consensus_return, "consensus return"), packet,
                                  source="consensus return", require_all=False)


def same_dimension(left, right, dimension):
    return left["dispositions"][dimension] == right["dispositions"][dimension] and (
        dimension != "language" or left["reason_code"] == right["reason_code"])


def consensus_result(bundle, first_returns, consensus_return, signoffs):
    custody, keys, first, second, packet = two_author_inputs(bundle, first_returns)
    joint = read_consensus(packet, consensus_return, signoffs)
    ratings = []
    for key in keys:
        task_id = key["task_id"]
        left, right = first[task_id], second[task_id]
        disputed = {dimension for dimension in CHOICES["answer"] if not same_dimension(left, right, dimension)}
        outcome = joint.get(task_id)
        if outcome is not None:
            if any(not same_dimension(left, outcome, dimension) for dimension in CHOICES["answer"].keys() - disputed):
                raise ValueError("A joint review cannot overwrite a first-pass agreement on an undisputed dimension")
            resolution = "two_author_consensus"
        elif not disputed:
            outcome = left
            resolution = "first_pass_agreement"
        else:
            outcome = {"dispositions": {dimension: "uncertain" if dimension in disputed else value
                                        for dimension, value in left["dispositions"].items()},
                       "reason_code": None if "language" in disputed else left["reason_code"],
                       "notes": "No signed consensus on the disputed judgment dimensions."}
            resolution = "unresolved_without_consensus"
        rating = key | fields(outcome, ("dispositions", "reason_code", "notes")) | judgments(outcome)
        ratings.append(rating | {"review_method": TWO_AUTHOR_METHOD, "resolution": resolution,
                                 "disputed_dimensions": sorted(disputed), "first_pass": [left, right]})
    agreement = {dimension: cohens_kappa(
        (first[task_id]["dispositions"][dimension], second[task_id]["dispositions"][dimension])
        for task_id in first
    ) for dimension in CHOICES["answer"]}
    return {"input_seals": custody["input_seals"], "approval_sha256": custody["approval_sha256"],
            "sample_sha256": custody["sample_sha256"], "reviewers": custody["reviewers"],
            "coverage": custody["coverage"], "pre_consensus_agreement": agreement,
            "resolution_counts": dict(Counter(row["resolution"] for row in ratings)), "ratings": ratings}


def consensus_finalize(args):
    if args.output.resolve().parent != args.bundle.resolve():
        raise ValueError("Store the final audit JSON alongside the original private bundle files")
    first_returns = [path.read_bytes().decode("utf-8") for path in args.returns]
    consensus_return = args.consensus.read_bytes().decode("utf-8") if args.consensus else None
    signoffs = [path.read_bytes().decode("utf-8") for path in args.signoffs or []]
    result = consensus_result(args.bundle, first_returns, consensus_return, signoffs)
    publish_once(args.output, json_document({"schema_version": SCHEMA, "review_method": TWO_AUTHOR_METHOD,
                    "first_returns": first_returns, "consensus_return": consensus_return,
                    "signoffs": signoffs, "result": result}))
    print(json.dumps(result["resolution_counts"], ensure_ascii=False))


def apply_two_author_ratings(scores, ratings_path, *, approval_sha256, sample_sha256, seal_sha256s):
    """Replay the authors' decisions and attach them only to matching sealed audit answers."""
    artifact = read_json(ratings_path)
    if artifact.get("schema_version") != SCHEMA or artifact.get("review_method") != TWO_AUTHOR_METHOD:
        raise ValueError("Expected a finalized two-author audit JSON")
    result = consensus_result(ratings_path.parent, artifact["first_returns"], artifact["consensus_return"], artifact["signoffs"])
    if (result != artifact["result"] or result["approval_sha256"] != approval_sha256
            or result["sample_sha256"] != sample_sha256 or sorted(result["input_seals"]) != sorted(seal_sha256s)):
        raise ValueError("Audit decision artifact changed or belongs to different sealed runs or frozen sample")
    index = {}
    for rating in result["ratings"]:
        verify_review_binding(rating)
        key = tuple(rating[field] for field in ANSWER_REVIEW_KEYS)
        if key in index:
            raise ValueError("Duplicate two-author audit route")
        index[key] = rating
    combined = []
    matched = set()
    for score in scores:
        key = tuple(score[field] for field in ANSWER_REVIEW_KEYS)
        if score["status"] != "ok" or not score["answer"].strip():
            combined.append(score)
            continue
        rating = index.get(key)
        if rating is None or rating["answer_sha256"] != score["answer_sha256"] or key in matched:
            raise ValueError(f"No matching unique two-author decision for sealed audit answer {key}")
        matched.add(key)
        combined.append(score | fields(rating, ("semantic_correct", "language_compliant")))
    if matched != index.keys():
        raise ValueError("Two-author audit ratings include routes absent from usable predictions")
    return combined, index


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    phases = command.add_subparsers(dest="phase", required=True)
    prep = phases.add_parser("prepare", help="Make two model-blinded offline HTML packets from sealed runs")
    prep.add_argument("--kind", choices=tuple(CHOICES), required=True)
    prep.add_argument("--predictions", nargs="+", type=Path, required=True)
    prep.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--reviewer-a", required=True)
    prep.add_argument("--reviewer-b", required=True)
    prep.add_argument("--confirmatory", action="store_true")
    prep.add_argument("--two-author", action="store_true", help="Use the reduced-v1 exploratory answer audit")
    prep.add_argument("--decision", type=Path)
    prep.add_argument("--seals", nargs=3, help="Independently captured confirmatory seal hashes in prediction path order")
    prep.add_argument("--sample", type=Path)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--qwen-v1-bundle", type=Path)
    prep.add_argument("--qwen-v1-seal")
    for name in ("adjudicate", "finalize"):
        phase = phases.add_parser(name)
        phase.add_argument("--bundle", type=Path, required=True)
        phase.add_argument("--returns", nargs=2, type=Path, metavar=("REVIEWER_A", "REVIEWER_B"), required=True)
        phase.add_argument("--adjudicator", required=True)
        phase.add_argument("--output", type=Path, required=True)
        if name == "finalize":
            phase.add_argument("--adjudicated", type=Path)
    for name in ("consensus-packet", "consensus-finalize"):
        phase = phases.add_parser(name)
        phase.add_argument("--bundle", type=Path, required=True)
        phase.add_argument("--returns", nargs=2, type=Path, required=True, metavar=("FIRST_AUTHOR", "SECOND_AUTHOR"))
        phase.add_argument("--output", type=Path, required=True)
        if name == "consensus-finalize":
            phase.add_argument("--consensus", type=Path)
            phase.add_argument("--signoffs", type=Path, nargs=2, metavar=("FIRST_SIGNOFF", "SECOND_SIGNOFF"))
    return command


if __name__ == "__main__":
    cli = parser()
    options = cli.parse_args()
    try:
        {"prepare": prepare, "adjudicate": adjudicate, "finalize": finalize, "consensus-packet": consensus_packet,
         "consensus-finalize": consensus_finalize}[options.phase](options)
    except (KeyError, ValueError, OSError) as exc:
        cli.exit(2, f"Review package error: {exc}\n")
