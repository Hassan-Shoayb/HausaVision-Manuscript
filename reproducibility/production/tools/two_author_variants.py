#!/usr/bin/env python3
"""Prepare private held-out variant packets after explicit two-author approval."""

import argparse
import base64
from datetime import date
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from hausavision.annotation_pilot import _benchmark_plan, _verified_rows
from hausavision.config import file_digest, object_digest
from hausavision.data import load_image, manifest_paths
from hausavision.evidence import json_document, publish_once
from hausavision.two_author_variants import (
    AUTHORS, PURPOSE, REVISION, SCOPE_DIGESTS, disputed, make_task, task_index, validate_drafts, validate_ledger,
    validate_reviews,
)


def read_json(path):
    def unique(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError(f"Duplicate JSON field in {path.name}")
        return fields

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def validate_approval(decision, assignments_sha):
    if (decision.get("protocol_revision") != REVISION or decision.get("approved_for_annotation") is not True
            or type(decision.get("schema_version")) is not int or decision["schema_version"] != 1
            or not isinstance(decision.get("authors"), list) or len(decision["authors"]) != 2
            or set(decision["authors"]) != set(AUTHORS.values()) or decision.get("assignments_sha256") != assignments_sha
            or not decision.get("manifest_sha256")):
        raise ValueError("Two-author approval of the exact reduced cohort and assignment SHA-256 is required")
    signed_date = decision.get("decision_date", "")
    if not isinstance(signed_date, str) or date.fromisoformat(signed_date).isoformat() != signed_date:
        raise ValueError("Enter the actual decision date in YYYY-MM-DD form")


def build_plan(manifest, assignments_path, decision_path):
    assignments_bytes = assignments_path.read_bytes()
    decision_bytes = decision_path.read_bytes()
    decision = read_json(decision_path)
    if decision_path.read_bytes() != decision_bytes:
        raise ValueError("Annotation approval changed during preparation")
    validate_approval(decision, sha256(assignments_bytes).hexdigest())
    provenance_path = manifest_paths(manifest.parent)["provenance"]
    provenance = read_json(provenance_path)
    if (provenance["manifest_sha256"]["candidate"] != decision["manifest_sha256"]
            or file_digest(manifest) != decision["manifest_sha256"]):
        raise ValueError("Approval does not name the candidate manifest in preparation provenance")
    rows, manifest_sha, provenance_sha = _verified_rows(manifest)
    verified = _benchmark_plan(rows, manifest_sha, provenance_sha, provenance, assignments_bytes.decode("utf-8"),
                               decision_bytes.decode("utf-8"))
    by_id = {row["qa_id"]: row for row in rows}
    owners = {qa_id: tuple(AUTHORS)[index % 2] for index, qa_id in enumerate(dict.fromkeys(
        item["qa_id"] for item in verified["tasks"]))}
    tasks = [make_task(by_id[item["qa_id"]], item["variant_type"], owners[item["qa_id"]]) for item in verified["tasks"]]
    task_index(tasks, rows)
    checksums = {key: verified[key] for key in SCOPE_DIGESTS}
    scope = {"purpose": PURPOSE, "split": "test", **checksums, "plan_sha256": object_digest({"tasks": tasks, **checksums})}
    return {"scope": scope, "tasks": tasks, "decision_json": decision_bytes.decode("utf-8"),
            "assignments_json": assignments_bytes.decode("utf-8"), "provenance_sha256": provenance_sha}, by_id


def open_plan(work, manifest):
    plan = read_json(work / "plan.json")
    scope = plan["scope"]
    decision = json.loads(plan["decision_json"])
    validate_approval(decision, scope["assignments_sha256"])
    if (scope["purpose"] != PURPOSE or scope["split"] != "test" or scope["manifest_sha256"] != decision["manifest_sha256"]
            or sha256(plan["decision_json"].encode("utf-8")).hexdigest() != scope["annotation_decision_sha256"]
            or sha256(plan["assignments_json"].encode("utf-8")).hexdigest() != scope["assignments_sha256"]
            or scope["plan_sha256"] != object_digest({"tasks": plan["tasks"], **{key: scope[key] for key in SCOPE_DIGESTS}})
            or file_digest(manifest_paths(manifest.parent)["provenance"]) != plan["provenance_sha256"]):
        raise ValueError("Saved plan differs from the approved cohort or assignments")
    if file_digest(manifest) != scope["manifest_sha256"]:
        raise ValueError("Use the approved manifest from this private annotation plan")
    rows, manifest_sha, provenance_sha = _verified_rows(manifest)
    if manifest_sha != scope["manifest_sha256"] or provenance_sha != plan["provenance_sha256"]:
        raise ValueError("The manifest or provenance changed while being read")
    return plan, task_index(plan["tasks"], rows)


def packets(plan, rows, stage, candidates=None, reviews=None):
    candidates = candidates or {}
    reviews = reviews or {}
    discussion = disputed(reviews)
    cards = {actor: [] for actor in AUTHORS}
    for task in plan["tasks"]:
        key = task["task_id"]
        source = rows[task["qa_id"]]
        card = {"task_id": key, "variant_type": task["variant_type"], "image_id": task["image_id"],
                "original": source["ques_ha"], "reference": source["ans_ha"]}
        if stage == "draft":
            cards[task["drafter"]].append(card | {"task_sha256": object_digest(task)})
        elif key in candidates:
            candidate = candidates[key]
            card |= {"candidate": candidate["question"], "candidate_sha256": object_digest(candidate)}
            if stage == "review":
                checker = next(actor for actor in AUTHORS if actor != task["drafter"])
                cards[checker].append(card)
            elif key in discussion:
                review = reviews[key]
                card |= {"review_sha256": object_digest(review), "prior_check": review["judgments"], "prior_note": review["notes"]}
                for actor in AUTHORS:
                    cards[actor].append(card)
    packets = {}
    for actor, items in cards.items():
        packet = {"schema_version": 1, "stage": stage, "actor": actor, "author_name": AUTHORS[actor],
                  "items": items, "plan_sha256": plan["scope"]["plan_sha256"]}
        packets[actor] = packet | {"packet_sha256": object_digest(packet)}
    return packets


def render(work, manifest, rows, stage_packets):
    template = Path(__file__).with_name("two_author_variants.html").read_text(encoding="utf-8")
    images = {}
    for packet in stage_packets.values():
        for card in packet["items"]:
            image_id = card["image_id"]
            if image_id not in images:
                source = next(row for row in rows.values() if row["image_id"] == image_id)
                with load_image(source, manifest) as image:
                    png = BytesIO()
                    image.save(png, format="PNG")
                images[image_id] = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode("ascii")
    for actor, packet in stage_packets.items():
        if not packet["items"]:
            continue
        payload = packet | {"images": {item["image_id"]: images[item["image_id"]] for item in packet["items"]}}
        escaped = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
        publish_once(work / f"{packet['stage']}-{actor}.html", template.replace("__PACKET_DATA__", escaped).encode("utf-8"))


def collect(paths, stage_packets):
    output = []
    seen = set()
    for path in paths:
        value = read_json(path)
        actor = value.get("actor")
        packet = stage_packets.get(actor)
        if packet is None or actor in seen or value.keys() != {"schema_version", "stage", "actor", "packet_sha256", "responses"}:
            raise ValueError("Expected one unedited export from each named author")
        seen.add(actor)
        if any(value[key] != packet[key] for key in ("schema_version", "stage", "actor", "packet_sha256")):
            raise ValueError("Return does not belong to the current exact packet")
        expected = {item["task_id"] for item in packet["items"]}
        responses = value["responses"]
        if (not isinstance(responses, list) or len(responses) != len(expected)
                or {record["task_id"] for record in responses} != expected
                or any(record.get("actor") != actor for record in responses)):
            raise ValueError("Finish every assigned card before returning this packet")
        output.extend(responses)
    if any(actor not in seen and packet["items"] for actor, packet in stage_packets.items()):
        raise ValueError("Missing a named author’s completed packet")
    return sorted(output, key=lambda row: (row["task_id"], row["actor"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    draft = commands.add_parser("draft")
    for option in ("manifest", "assignments", "decision", "output-dir"):
        draft.add_argument(f"--{option}", type=Path, required=True)
    for name in ("review", "consensus", "finalize"):
        phase = commands.add_parser(name)
        phase.add_argument("--manifest", type=Path, required=True)
        phase.add_argument("--work", type=Path, required=True)
        phase.add_argument("--returns", nargs="*", type=Path, required=True,
                           help="Unedited returns. Needs one file for each assigned author")
        if name == "finalize":
            phase.add_argument("--consensus", nargs=2, type=Path)
            phase.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.stage == "draft":
            plan, rows = build_plan(args.manifest, args.assignments, args.decision)
            args.output_dir.mkdir(parents=True, mode=0o700)
            publish_once(args.output_dir / "plan.json", json_document(plan))
            render(args.output_dir, args.manifest, rows, packets(plan, rows, "draft"))
            print("Prepared two private draft packets, 20 assignments each.")
            return
        plan, rows = open_plan(args.work, args.manifest)
        if args.stage == "review":
            drafts = collect(args.returns, packets(plan, rows, "draft"))
        else:
            drafts = read_json(args.work / "received-drafts.json")
        candidates = validate_drafts(plan["tasks"], rows, drafts)
        review_packets = packets(plan, rows, "review", candidates)
        if args.stage == "review":
            publish_once(args.work / "received-drafts.json", json_document(drafts))
            render(args.work, args.manifest, rows, review_packets)
            print(f"Prepared {len(candidates)} cross-author checks.")
            return
        reviews = collect(args.returns, review_packets)
        indexed = validate_reviews(candidates, reviews)
        consensus_packets = packets(plan, rows, "consensus", candidates, indexed)
        if args.stage == "consensus":
            render(args.work, args.manifest, rows, consensus_packets)
            print(f"Prepared {len(disputed(indexed))} shared discussion cards; unresolved cases stay uncertain.")
            return
        consensus = collect(args.consensus, consensus_packets) if args.consensus else []
        ledger = {"schema_version": 1, "scope": plan["scope"], "tasks": plan["tasks"], "drafts": drafts,
                  "cross_reviews": reviews, "consensus": consensus}
        _, summary = validate_ledger(ledger, rows.values(), plan["scope"]["manifest_sha256"])
        publish_once(args.output, json_document(ledger))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"Variant packet error: {exc}\n")


if __name__ == "__main__":
    main()
