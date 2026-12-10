"""Command-line entry points for data preparation, experiments, scoring and exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .config import canonical_json, file_digest, read_config

CONTROL_COMPARISONS = (
    {"name": "Text-only control", "baseline": "hausa_image", "challenger": "hausa_text_only"},
    {"name": "Mismatched-image control", "baseline": "hausa_image", "challenger": "hausa_mismatched_image"},
    {"name": "Translation pivot", "baseline": "hausa_question_english_answer", "challenger": "translation_pivot"},
    {"name": "Translation vs gold English", "baseline": "english_image", "challenger": "translation_pivot"},
    {"name": "English answers, different question languages", "baseline": "english_image", "challenger": "hausa_question_english_answer"},
    {"name": "Hausa answers, different question languages", "baseline": "english_question_hausa_answer", "challenger": "hausa_image"},
    {"name": "English questions, different answer languages", "baseline": "english_image", "challenger": "english_question_hausa_answer"},
    {"name": "Hausa questions, different answer languages", "baseline": "hausa_question_english_answer", "challenger": "hausa_image"},
)


def _emit(value: object) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False, default=str)
        file.write("\n")


def _predictions(paths: list[Path], *, confirmatory: bool, _allow_fixture: bool = False) -> tuple[list[dict], dict | None]:
    from .evidence import verify_run

    rows = []
    study = None
    model_keys = set()
    for path in paths:
        run = verify_run(path, allow_fixture=_allow_fixture)
        snapshot = run.manifest["snapshot"]
        mode = snapshot["configuration"]["mode"]
        if confirmatory != (mode == "confirmatory"):
            raise ValueError("Select the explicit confirmatory option for approved runs; do not mix run modes")
        if snapshot["model"] in model_keys:
            raise ValueError("Provide a single verified archive per checkpoint")
        if run.summary["status"] != "complete":
            raise ValueError(f"Archive has no usable predictions; inspect hausavision verify: {path}")
        model_keys.add(snapshot["model"])
        run_study = {"approval": snapshot["approval"], "study": snapshot["study"],
                     "models": snapshot["configuration"]["models"], "mode": mode,
                     "evidence_kind": snapshot["evidence_kind"]}
        if study is not None and run_study != study:
            raise ValueError("Analysis inputs must share one study, evidence kind, and run mode")
        study = run_study
        rows.extend(run.records)
    if not rows:
        raise ValueError("No verified prediction records")
    return rows, study


def _score(args, *, confirmatory=False):
    from .evaluation import evaluate_predictions, read_jsonl

    rows, study = _predictions(args.predictions, confirmatory=confirmatory)
    ratings = read_jsonl(args.ratings) if args.ratings else []
    return evaluate_predictions(rows, ratings=ratings, confirmatory=confirmatory), study


def _analyze(args, scores: list[dict], study: dict | None):
    from .evaluation import read_jsonl
    from .statistics import DEFAULT_COMPARISONS, analyze_experiment

    ratings = read_jsonl(args.pair_ratings) if args.pair_ratings else []
    if study is not None and study["mode"] == "confirmatory":
        if any(getattr(args, key, None) is not None for key in ("replicates", "seed", "min_clusters")):
            raise ValueError("Confirmatory analysis uses the settings frozen in the approval artifact")
        approval = study["approval"]["snapshot"]
        frozen = dict(approval["analysis"])
        frozen.pop("schema_version")
        return analyze_experiment(scores, pair_ratings=ratings, confirmatory=True, planned_models=study["models"],
                                  comparisons=approval["comparisons"], **frozen)
    settings = {key: getattr(args, key) for key in ("replicates", "seed", "min_clusters") if getattr(args, key) is not None}
    available = {row["condition"] for row in scores}
    comparisons = [entry for entry in (*DEFAULT_COMPARISONS, *CONTROL_COMPARISONS)
                   if {entry["baseline"], entry["challenger"]} <= available]
    return analyze_experiment(scores, pair_ratings=ratings, confirmatory=False, comparisons=comparisons, **settings)


def _selected_examples(path: Path, scores: list[dict], dataset: list[dict]) -> list[dict]:
    identifiers = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(identifiers, list) or not identifiers or not all(isinstance(key, str) for key in identifiers)
            or len(set(identifiers)) != len(identifiers)):
        raise ValueError("Qualitative example selection must be a nonempty JSON list of distinct prediction IDs")
    predictions = {row["prediction_id"]: row for row in scores}
    images = {row["image_id"]: row for row in dataset}
    result = []
    for prediction_id in identifiers:
        if prediction_id not in predictions:
            raise ValueError(f"Selected example does not match the verified prediction archive: {prediction_id}")
        row = predictions[prediction_id]
        image = images.get(row["presented_image_id"])
        if row["presented_image_id"] is not None and image is None:
            raise ValueError(f"Selected example image is missing from the verified manifest: {prediction_id}")
        result.append({key: row.get(key) for key in (
            "prediction_id", "model", "condition", "qa_id", "presented_image_id", "question", "reference", "answer",
            "status", "requested_language", "semantic_correct", "language_compliant",
        )} | {"local_image_path": image["image_path"] if image else None})
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hausavision", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Inspect the Python and accelerator environment")

    fetch = commands.add_parser("download", help="Download and checksum the pinned HaVQA shards")
    fetch.add_argument("directory", type=Path)
    prepare = commands.add_parser("prepare", help="Build official and candidate image-disjoint manifests")
    prepare.add_argument("shards", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--exposed-images", type=Path, help="Previously exposed decoded image IDs, one SHA-256 per line")

    plan = commands.add_parser("plan", help="Validate a run and count intended inputs without loading weights")
    plan.add_argument("config", type=Path)
    plan.add_argument("--items", type=Path, help="Write exact private cohort and prompt metadata, once")

    approve = commands.add_parser("approve", help="Record researcher approval of the exact confirmatory study")
    approve.add_argument("config", type=Path)
    approve.add_argument("--output", type=Path, required=True)
    approve.add_argument("--analysis-plan", type=Path, required=True)
    approve.add_argument("--researcher", required=True)
    approve.add_argument("--protocol-revision", required=True)
    approve.add_argument("--decision-record", type=Path, required=True,
                         help="Author-completed scientific decisions and holdout exposure record")
    approve.add_argument("--calibration-record", type=Path, help="Reviewed development calibration if significance testing is enabled")
    approve.add_argument("--pilot-run", type=Path, action="append", required=True, help="Sealed development predictions, once per model")
    approve.add_argument("--qwen-v1-bundle", type=Path, help="Original v1 bundle for the archived Qwen pilot")
    approve.add_argument("--qwen-v1-seal-sha256", help="Recorded original seal of the archived Qwen pilot")

    run = commands.add_parser("run", help="Run or resume one or more configured models")
    run.add_argument("config", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--model", choices=("qwen", "gemma", "internvl"))
    run.add_argument("--approval", type=Path)

    verify = commands.add_parser("verify", help="Validate a complete immutable prediction archive")
    verify.add_argument("predictions", type=Path)
    verify.add_argument("--seal-sha256", help="Independent checksum captured when the run was sealed")
    verify.add_argument("--qwen-v1-bundle", type=Path, help="Use the original verifier for the Qwen v1 pilot only")

    compare = commands.add_parser("compare-pilots", help="Reconcile sealed development runs for the amended pilot")
    compare.add_argument("config", type=Path)
    compare.add_argument("predictions", type=Path, nargs="+")
    compare.add_argument("--qwen-v1-bundle", type=Path, help="Original v1 bundle for the archived Qwen pilot")
    compare.add_argument("--qwen-v1-seal-sha256", help="Recorded original seal of the archived Qwen pilot")
    compare.add_argument("--output", type=Path, required=True, help="New private descriptive comparison receipt")

    review = commands.add_parser("join-reviews", help="Verify and link finalized blinded reviews")
    review.add_argument("--tasks", type=Path, required=True, help="Original reviewer-facing JSONL")
    review.add_argument("--key", type=Path, required=True, help="Complete private index from the same bundle")
    review.add_argument("--decisions", type=Path, required=True, help="Final JSONL with both original judgments per task")
    review.add_argument("--kind", choices=("answer", "pair"), required=True)
    review.add_argument("--output", type=Path, required=True, help="New private output file")

    for name in ("evaluate", "analyze", "figures"):
        command = commands.add_parser(name, help=f"{name.capitalize()} actual persisted prediction records")
        command.add_argument("predictions", type=Path, nargs="+")
        command.add_argument("--ratings", type=Path, help="Independent human semantic and language judgments")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--confirmatory", action="store_true")
        if name in ("analyze", "figures"):
            command.add_argument("--pair-ratings", type=Path, help="Human judgments of semantic answer non-equivalence")
            for option in ("replicates", "seed", "min-clusters"):
                command.add_argument(f"--{option}", type=int)
        if name == "figures":
            command.add_argument("--dataset-manifest", type=Path)
            command.add_argument("--reviewed-errors", type=Path)
            command.add_argument("--example-ids", type=Path, help="Private qualitative examples from a JSON list of verified prediction IDs")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            from .models import inspect_environment

            _emit(inspect_environment())
        elif args.command == "download":
            from .data import download_release

            _emit(download_release(args.directory))
        elif args.command == "prepare":
            from .data import prepare_release

            exposed = args.exposed_images.read_text(encoding="utf-8").split() if args.exposed_images else ()
            _emit(prepare_release(args.shards, args.output, exposed_image_ids=exposed))
        elif args.command == "verify":
            from .evidence import verify_run

            if args.qwen_v1_bundle:
                from .pilot_revision import verify_qwen_v1

                result = verify_qwen_v1(args.predictions, args.qwen_v1_bundle, args.seal_sha256)
            else:
                result = verify_run(args.predictions, seal_sha256=args.seal_sha256)
            _emit(result.summary)
        elif args.command == "compare-pilots":
            from .evidence import json_document, publish_once
            from .pilot_revision import compare_pilots

            comparison = compare_pilots(
                read_config(args.config), args.predictions, v1_bundle=args.qwen_v1_bundle,
                v1_seal_sha256=args.qwen_v1_seal_sha256,
            )
            publish_once(args.output, json_document(comparison))
            _emit(comparison)
        elif args.command == "join-reviews":
            from .evaluation import read_jsonl
            from .evidence import publish_once
            from .human import attach_review_keys

            rows = attach_review_keys(
                read_jsonl(args.decisions), read_jsonl(args.key), public_tasks=read_jsonl(args.tasks),
            )
            if not rows or any(row["review_kind"] != args.kind for row in rows):
                raise ValueError(f"Provide finalized {args.kind} decisions only")
            publish_once(args.output, "".join(canonical_json(row) + "\n" for row in rows).encode("utf-8"))
            _emit({"kind": args.kind, "joined": len(rows), "output": str(args.output)})
        elif args.command in ("plan", "approve", "run"):
            from .experiment import approve_plan, make_plan, run_experiment

            config = read_config(args.config)
            if args.command == "plan":
                from .evidence import json_document, publish_once
                from .experiment import _study_fingerprint

                plan = make_plan(config)
                if args.items:
                    publish_once(args.items, json_document(plan.description() | {
                        "study": _study_fingerprint(plan),
                        "items": [item.fields() for item in plan.items],
                        "model_runtime": {key: config.runtime_for(key) for key in config.values["models"]},
                        "model_generation": {key: config.generation_for(key) for key in config.values["models"]},
                    }))
                _emit(plan.description())
            elif args.command == "approve":
                _emit(approve_plan(
                    make_plan(config), args.output, researcher=args.researcher,
                    protocol_revision=args.protocol_revision, analysis_plan=args.analysis_plan,
                    decision_record=args.decision_record, pilot_runs=args.pilot_run, calibration_record=args.calibration_record,
                    qwen_v1_bundle=args.qwen_v1_bundle, qwen_v1_seal_sha256=args.qwen_v1_seal_sha256,
                ))
            else:
                results = run_experiment(config, args.output, model=args.model, approval=args.approval)
                _emit(results)
                return 2 if any(result["status"] != "complete" for result in results) else 0
        else:
            from .evaluation import summarize_scores, write_csv

            ratings_paths = {key: getattr(args, key, None) for key in (
                "ratings", "pair_ratings", "reviewed_errors", "dataset_manifest", "example_ids",
            )}
            inputs = {key: file_digest(path) for key, path in ratings_paths.items() if path is not None}
            seals = [file_digest(path.with_name("complete.json")) for path in args.predictions]
            scores, study = _score(args, confirmatory=args.confirmatory)
            args.output.mkdir(parents=True, exist_ok=False)
            if args.command == "evaluate":
                write_csv(args.output / "scores.csv", scores)
                _write_json(args.output / "summary.json", summarize_scores(scores))
            else:
                analysis = _analyze(args, scores, study)
                if args.command == "figures":
                    from . import data
                    from .evaluation import pair_scores, read_jsonl
                    from .figures import generate_publication_artifacts
                    from .human import error_candidates

                    if args.dataset_manifest and inputs["dataset_manifest"] != study["study"]["inputs"]["manifest"]:
                        raise ValueError("Publication dataset manifest must match the verified study")
                    if args.example_ids and not args.dataset_manifest:
                        raise ValueError("Qualitative examples require the verified study dataset manifest")
                    dataset = data.load_manifest(args.dataset_manifest) if args.dataset_manifest else []
                    reviewed = read_jsonl(args.reviewed_errors) if args.reviewed_errors else []
                    pair_ratings = read_jsonl(args.pair_ratings) if args.pair_ratings else []
                    pairs = [pair for contrast in analysis for pair in pair_scores(
                        scores, contrast["model"], contrast["baseline"], contrast["challenger"],
                        variant_type=contrast["variant_type"], confirmatory=args.confirmatory, pair_ratings=pair_ratings,
                    )]
                    examples = _selected_examples(args.example_ids, scores, dataset) if args.example_ids else None
                    _emit(generate_publication_artifacts(args.output, scores, analyses=analysis, pairs=pairs,
                          dataset_rows=dataset, error_rows=error_candidates(scores, annotations=reviewed, confirmatory=args.confirmatory)))
                    if examples is not None:
                        from .evidence import json_document, publish_once

                        publish_once(args.output / "private_qualitative_examples.json", json_document({"examples": examples}))
                _write_json(args.output / "analysis.json", analysis)
            if any(file_digest(ratings_paths[key]) != checksum for key, checksum in inputs.items()) or (
                [file_digest(path.with_name("complete.json")) for path in args.predictions] != seals
            ):
                raise ValueError("An input artifact changed during analysis; discard the incomplete analysis directory")
            derived_files = {path.name: file_digest(path) for path in sorted(args.output.iterdir()) if path.is_file()}
            supplied_models = sorted({row["model"] for row in scores})
            _write_json(args.output / "artifact_manifest.json", {
                "schema_version": 1, "operation": args.command, "study": study,
                "confirmed": args.confirmatory,
                "models_supplied": supplied_models, "models_missing": sorted(set(study["models"]) - set(supplied_models)),
                "prediction_seals_sha256": seals, "input_sha256": inputs, "output_sha256": derived_files,
            })
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"hausavision: {exc}", file=sys.stderr)
        return 2
    return 0
