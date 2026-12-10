"""Build and stage a private GPU bundle for the approved reduced study."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory


CONFIG = Path("configs/confirmatory-reduced.toml")
RECEIPT = Path("TRANSFER.json")
APPROVAL = Path("approved/reduced-approval.json")
MODELS = ("qwen", "gemma", "internvl")
SCOPE = "approved_reduced_exploratory"
PROTOCOL_REVISION = "reduced-v1"
MAX_VARIANTS_PER_FAMILY = 20


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sha256(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Supply the independently recorded lowercase SHA-256")
    return value


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def approved_plan(root, approval_path, approval_sha256):
    """Check the approval and source anchors before opening the private QA manifest."""
    from hausavision.config import read_config
    from hausavision.evidence import PRODUCTION, load_json_bytes
    from hausavision.experiment import _source_digest, _validate_approval, make_plan

    expected_sha = sha256(approval_sha256)
    if not approval_path.is_file():
        raise ValueError("Author approval and exact cohort approval are required before preparing the GPU material")
    approval, actual_sha = load_json_bytes(approval_path)
    if actual_sha != expected_sha:
        raise ValueError("Machine approval SHA-256 does not match the independently recorded value")
    if (approval.get("schema_version") != 2 or approval.get("evidence_kind") != PRODUCTION
            or not approval.get("decision_record_sha256") or not approval.get("approved_at")
            or approval.get("protocol_revision") != PROTOCOL_REVISION or not approval.get("researcher")
            or set(approval.get("pilot_evidence", {})) != set(MODELS)):
        raise ValueError("Use the repository's reduced-v1 production approval for all three models and both author declarations")
    if approval.get("analysis", {}).get("run_test") is not False:
        raise ValueError("The reduced-v1 design uses descriptive estimation and has hypothesis tests disabled")

    config_path = root / CONFIG
    study = approval["study"]
    if study["configuration_sha256"] != digest(config_path) or study["source_sha256"] != _source_digest():
        raise ValueError("The reduced configuration and code must match their approval before planning")
    config = read_config(config_path)
    plan = make_plan(config)
    _validate_approval(plan, approval_path, PRODUCTION)

    model_keys = tuple(config.values["models"])
    if (model_keys != MODELS or config.values["split"] != "test"
            or set(config.values["conditions"]) != {"english_image", "hausa_image", "hausa_variant"}
            or set(config.values.get("variant_types", ())) != {"orthographic", "hooked_letter", "paraphrase"}
            or config.values.get("variant_review") != "two_author_exploratory"
            or any(config.runtime_for(model) != {"device": "cuda", "batch_size": 1, "dtype": "float16", "quantization": None}
                   or config.generation_for(model) != {"max_new_tokens": 48, "do_sample": False, "thinking": False}
                   for model in model_keys)):
        raise ValueError("The approved configuration differs from the reduced scope or the tested FP16 pilot settings")

    counts = Counter()
    family_images = {"E05": set(), "E06": set()}
    for item in plan.items:
        if item.image is None or item.image["image_id"] != item.row["image_id"]:
            raise ValueError("Reduced-study requests must use the original image")
        if item.variant:
            family = "E06" if item.variant["variant_type"] == "paraphrase" else "E05"
            if item.image["image_id"] in family_images[family]:
                raise ValueError(f"At most one {family} variant per original image is permitted")
            family_images[family].add(item.image["image_id"])
        else:
            family = "E01" if item.condition == "english_image" else "E02"
        counts[family] += 1
    if counts["E01"] != counts["E02"] or not all(0 < counts[key] <= MAX_VARIANTS_PER_FAMILY for key in family_images):
        raise ValueError("Require matched bilingual baselines and 1–20 approved variants per robustness family")
    return plan, approval, dict(counts)


def _bundle_files(root, plan, approval_path):
    from hausavision.data import load_image, manifest_paths

    files = {
        Path("README.md"), Path("pyproject.toml"), Path("uv.lock"), CONFIG,
        Path("tools/confirmatory_transfer.py"),
        *(Path(f"requirements/{model}.txt") for model in (*MODELS, "model-vision")),
    }
    files.update(path.relative_to(root) for path in (root / "src/hausavision").rglob("*")
                 if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".html"})
    files.update(path.resolve().relative_to(root) for path in (
        plan.manifest, plan.config.file("variants"), manifest_paths(plan.manifest.parent)["provenance"],
    ))
    image_rows = {item.image["image_path"]: item.image for item in plan.items}
    for row in image_rows.values():
        with load_image(row, plan.manifest):
            pass
        image = plan.manifest.parent / row["image_path"]
        files.add(image.resolve().relative_to(root))
    return {path: root / path for path in files} | {APPROVAL: approval_path}


def write_bundle(output, files, metadata):
    """Write an inventory-checked archive without replacing previous evidence."""
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"A private archive already exists at {output}")
    hashes = {path.as_posix(): digest(source) for path, source in sorted(files.items())}
    receipt = json_bytes(metadata | {"file_sha256": hashes})
    with NamedTemporaryFile(dir=output.parent, prefix=".confirmatory-") as pending:
        with tarfile.open(fileobj=pending, mode="w:gz", dereference=True) as archive:
            for target, source in sorted(files.items()):
                archive.add(source, arcname=f"HausaVision/{target.as_posix()}", recursive=False)
            info = tarfile.TarInfo(f"HausaVision/{RECEIPT}")
            info.size = len(receipt)
            archive.addfile(info, io.BytesIO(receipt))
        pending.flush()
        os.fsync(pending.fileno())
        pending.seek(0)
        archive_sha256 = file_digest(pending, "sha256").hexdigest()
        pending.seek(0)
        with tarfile.open(fileobj=pending, mode="r:gz") as archive:
            checked, members = inspect_bundle(archive)
            for relative in hashes:
                with archive.extractfile(members[relative]) as stream:
                    if file_digest(stream, "sha256").hexdigest() != checked["file_sha256"][relative]:
                        raise ValueError(f"A payload changed during archive creation: {relative}")
        os.link(pending.name, output)
    return archive_sha256


def regular_members(archive, expected_root):
    members = {}
    for member in archive.getmembers():
        path = PurePosixPath(member.name)
        if (not member.isfile() or len(path.parts) < 2 or path.parts[0] != expected_root
                or ".." in path.parts or member.name != path.as_posix()):
            raise ValueError("Unexpected path, non-file or link in the GPU archive")
        relative = path.relative_to(expected_root).as_posix()
        if relative in members:
            raise ValueError("Duplicate archive member")
        members[relative] = member
    return members


def inspect_bundle(archive):
    members = regular_members(archive, "HausaVision")
    with archive.extractfile(members.pop(RECEIPT.as_posix())) as stream:
        receipt = json.load(stream)
    hashes = receipt["file_sha256"]
    if receipt["scope"] != SCOPE or members.keys() != hashes.keys():
        raise ValueError("Transfer receipt does not match the reduced scope and archive inventory")
    return receipt, members


def extract_members(archive, members, target):
    for relative, member in members.items():
        output = target / relative
        output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with archive.extractfile(member) as content, output.open("xb") as file:
            shutil.copyfileobj(content, file)
        output.chmod(0o600)


def stage(archive_path, expected_sha, workspace):
    workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = workspace / "HausaVision"
    with archive_path.open("rb") as outer:
        if file_digest(outer, "sha256").hexdigest() != sha256(expected_sha):
            raise ValueError("GPU transfer archive SHA-256 does not match the recorded value")
        outer.seek(0)
        with tarfile.open(fileobj=outer, mode="r:gz") as archive:
            receipt, members = inspect_bundle(archive)
            if target.exists():
                if not target.is_dir() or target.is_symlink():
                    raise ValueError("Expected the existing private staged directory")
                if (target / RECEIPT).read_bytes() != json_bytes(receipt):
                    raise ValueError("Private workspace has another archive receipt; choose a new workspace")
                verify_files(target, receipt)
            else:
                with TemporaryDirectory(dir=workspace, prefix=".staging-") as tmp:
                    extracted = Path(tmp)
                    extract_members(archive, members, extracted)
                    verify_files(extracted, receipt)
                    (extracted / RECEIPT).write_bytes(json_bytes(receipt))
                    (extracted / RECEIPT).chmod(0o600)
                    extracted.rename(target)
    return target


def verify_files(root, receipt):
    for relative, expected in receipt["file_sha256"].items():
        path = root / relative
        if path.resolve() != path or not path.is_file() or digest(path) != sha256(expected):
            raise ValueError(f"Staged file does not match the archived payload: {relative}")


def import_run(archive_path, receipt_path, archive_sha, seal_sha, approval_path, approval_sha, model, output):
    """Verify an exact returned production run before publishing its files locally."""
    from hausavision.evidence import PRODUCTION, RUN_FILES, load_json_bytes, verify_run

    if model not in MODELS:
        raise ValueError("Select a pinned model for the returned run")
    receipt = json.loads(receipt_path.read_bytes())
    expected = {
        "archive": archive_path.name, "archive_sha256": sha256(archive_sha),
        "seal_sha256": sha256(seal_sha), "approval_sha256": sha256(approval_sha), "model": model,
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("Returned receipt disagrees with the independently recorded identifiers")
    approval, actual_approval_sha = load_json_bytes(approval_path)
    if (actual_approval_sha != approval_sha or approval.get("evidence_kind") != PRODUCTION
            or approval.get("protocol_revision") != PROTOCOL_REVISION
            or receipt.get("study") != approval.get("study")):
        raise ValueError("Returned study differs from the locally recorded reduced-v1 production approval")

    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    final = output / model
    if final.exists() or final.is_symlink():
        raise FileExistsError(f"An imported run already exists at {final}")
    with archive_path.open("rb") as outer, TemporaryDirectory(dir=output, prefix=".returned-") as tmp:
        if file_digest(outer, "sha256").hexdigest() != archive_sha:
            raise ValueError("Returned results archive SHA-256 does not match the recorded value")
        outer.seek(0)
        staged = Path(tmp)
        with tarfile.open(fileobj=outer, mode="r:gz") as archive:
            members = regular_members(archive, model)
            if members.keys() != {*RUN_FILES, "complete.json"}:
                raise ValueError("Returned archive must contain exactly the five sealed run files")
            extract_members(archive, members, staged)
        result = verify_run(staged / "predictions.jsonl", seal_sha256=seal_sha)
        snapshot = result.manifest["snapshot"]
        if (any(receipt.get(key) != value for key, value in result.summary.items())
                or result.summary["model"] != model or result.summary["run_mode"] != "confirmatory"
                or snapshot.get("approval") != {"sha256": approval_sha, "snapshot": approval}):
            raise ValueError("The sealed run does not match the receipt and exact local approval")
        # Reserve the destination without replacing an existing archive from another import.
        final.mkdir(mode=0o700)
        try:
            staged.rename(final)
        except OSError:
            final.rmdir()
            raise
    return result.summary | {"path": str(final / "predictions.jsonl")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Create an archive from the production approval and frozen input files")
    build.add_argument("--approval", type=Path, required=True)
    build.add_argument("--approval-sha256", required=True)
    build.add_argument("--output", type=Path, required=True)
    extract = commands.add_parser("stage", help="Validate and stage an archive on private scratch")
    extract.add_argument("--bundle", type=Path, required=True)
    extract.add_argument("--bundle-sha256", required=True)
    extract.add_argument("--workspace", type=Path, required=True)
    check = commands.add_parser("check", help="Validate staged files and exact approval without loading weights")
    check.add_argument("--approval-sha256", required=True)
    returned = commands.add_parser("import-run", help="Verify and import one sealed GPU result without replacing evidence")
    returned.add_argument("--archive", type=Path, required=True)
    returned.add_argument("--receipt", type=Path, required=True)
    returned.add_argument("--archive-sha256", required=True)
    returned.add_argument("--seal-sha256", required=True)
    returned.add_argument("--approval", type=Path, required=True)
    returned.add_argument("--approval-sha256", required=True)
    returned.add_argument("--model", choices=MODELS, required=True)
    returned.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]

    if args.command == "stage":
        print(stage(args.bundle, args.bundle_sha256, args.workspace.resolve()))
    elif args.command == "import-run":
        sys.path.insert(0, str(root / "src"))
        result = import_run(args.archive, args.receipt, args.archive_sha256, args.seal_sha256,
                            args.approval, args.approval_sha256, args.model, args.output)
        print(json_bytes(result).decode("utf-8"), end="")
    else:
        sys.path.insert(0, str(root / "src"))
        approval_path = args.approval.resolve() if args.command == "build" else root / APPROVAL
        if args.command == "check":
            receipt = json.loads((root / RECEIPT).read_bytes())
            verify_files(root, receipt)
        plan, approval, counts = approved_plan(root, approval_path, args.approval_sha256)
        summary = {
            "scope": SCOPE, "protocol_revision": approval["protocol_revision"],
            "approval_sha256": args.approval_sha256, "study": approval["study"],
            "condition_counts_per_model": counts, "requests_per_model": sum(counts.values()),
            "total_requests": len(MODELS) * sum(counts.values()),
        }
        if args.command == "build":
            files = _bundle_files(root, plan, approval_path)
            summary["archive_sha256"] = write_bundle(args.output, files, summary)
        elif any(receipt.get(key) != value for key, value in summary.items()):
            raise ValueError("Staged transfer metadata differs from the verified study")
        print(json_bytes(summary).decode("utf-8"), end="")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
