#!/usr/bin/env python3
"""Prepare and coordinate private HaVQA variant annotation across four human roles."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hausavision import annotation_pilot as pilot


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("pilot", "benchmark", "packet", "ingest", "status", "export-ledger"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        if name not in ("pilot", "benchmark"):
            command.add_argument("--plan", type=Path, required=True)
            command.add_argument("--state", type=Path, required=True)
        if name in ("packet", "ingest", "export-ledger"):
            command.add_argument("--output", type=Path, required=True)
        if name in ("pilot", "benchmark", "packet"):
            command.add_argument("--actor-id", required=True, help="pseudonymous ID assigned by the coordinator")
        if name == "pilot":
            command.add_argument("--output-dir", type=Path, required=True)
            command.add_argument("--images", type=int, default=12)
            command.add_argument("--seed", type=int, default=42)
        elif name == "benchmark":
            command.add_argument("--output-dir", type=Path, required=True)
            command.add_argument("--assignments", type=Path, required=True, help="Author-selected test QA and variant types")
            command.add_argument("--decision", type=Path, required=True, help="Dated author annotation approval and exposure record")
        elif name == "packet":
            command.add_argument("--stage", choices=pilot.STAGES, required=True)
        elif name == "ingest":
            command.add_argument("--submission", type=Path, required=True)
    return root


def main() -> int:
    args = parser().parse_args()
    try:
        if args.command in ("pilot", "benchmark"):
            if args.command == "pilot":
                plan = pilot.build_plan(args.manifest, seed=args.seed, count=args.images)
            else:
                plan = pilot.build_benchmark_plan(args.manifest, args.assignments.read_bytes().decode("utf-8"),
                                                 args.decision.read_bytes().decode("utf-8"))
            state = pilot.new_state(plan)
            draft = pilot.packet(plan, state, args.manifest, "draft", args.actor_id)
            args.output_dir.mkdir(parents=True, mode=0o700)
            pilot.write_json(args.output_dir / f"{args.command}-plan.json", plan)
            pilot.write_json(args.output_dir / "state-v001.json", state)
            pilot.write_packet(args.output_dir / "draft.html", draft)
        else:
            plan = pilot.read_json(args.plan)
            state = pilot.read_json(args.state)
            if args.command == "packet":
                artifact = pilot.packet(plan, state, args.manifest, args.stage, args.actor_id)
                pilot.write_packet(args.output, artifact)
                print(f"{len(artifact['items'])} matching assignments in {args.output}")
                return 0
            if args.command == "ingest":
                state = pilot.ingest(plan, state, args.manifest, pilot.read_json(args.submission))
                pilot.write_json(args.output, state)
            if args.command == "export-ledger":
                count = pilot.export_ledger(plan, state, args.manifest, args.output)
                print(f"{count} approved {plan['split']} variants in {args.output}")
                return 0
        print(json.dumps(pilot.status(plan, state, args.manifest), ensure_ascii=False, indent=2))
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"variant_annotations: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
