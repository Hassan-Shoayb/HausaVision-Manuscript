"""Verify frozen development pilots using their original sources."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from .config import RunConfig, file_digest, object_digest
from .evidence import VerifiedRun, verify_run

V1_BUNDLE_SHA256 = "9aa2dc860755e0e9384f679ed02666c26c7e72f90fa7060792b4940eaaa5e5e6"
V1_CONFIG_SHA256 = "b42e765059b10eaeade5b3995e89f64c563609a77123994997180050c8bf6702"
V1_SOURCE_SHA256 = "fdd72d40b97abc982f14f3597189c8869b33c32ee8e2865933e0a6a7325c76fc"
V2_CONFIG = "gpu-pilot-v2.toml"
V2_CONFIG_SHA256 = "4fc1e9a6e77499bccf67775769c1d1935cfdd370a655fd1010ae124df7227ff7"
V2_SOURCE_SHA256 = "181dbd5ca662a35dbf405d92fdb5846dd76b9a7fe68bdca1253ac32e5b936ab0"
V2_BUNDLE_SHA256 = "a3a87dd174513f9cde14e024f4fae42e6b20fd800034213bdb1bdbdb435cc74a"
V2_BUNDLE = Path("artifacts/gpu-pilot-transfer/hausavision-gpu-pilot-input-v2.tar.gz")
V2_MANIFEST = "../data/pilot-validation/candidate_image_disjoint.jsonl"
PILOT_MANIFEST_SHA256 = "adc42d3dc1153c1cb34dd3625146e072377821c1756a195f078c35ac20b72a5e"
PILOT_COHORT_SHA256 = "0ef64ac8c7b09f095173df79bd8d3fdd398818567d5b2282e1f7f53d5cbe7838"
PILOT_COUNTS = {"english_image": 8, "hausa_image": 8}

_ARCHIVED_VERIFIER = """
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from hausavision.evidence import verify_run
try:
    run = verify_run(Path(sys.argv[2]), seal_sha256=sys.argv[3])
except (KeyError, OSError, ValueError) as error:
    sys.exit(str(error))
print(json.dumps(vars(run), ensure_ascii=False))
"""


def check_pilot_config(config: RunConfig, manifest: Path) -> None:
    configuration_sha256 = file_digest(config.path)
    if configuration_sha256 == V1_CONFIG_SHA256:
        raise ValueError("The E4B pilot v1 is archival. Use the original v1 bundle to reproduce it or select gpu-pilot-v2.toml.")
    if config.path.name == V2_CONFIG and (
        configuration_sha256 != V2_CONFIG_SHA256 or config.mode != "development" or config.values["split"] != "validation"
        or config.values["manifest"] != V2_MANIFEST or file_digest(manifest) != PILOT_MANIFEST_SHA256
    ):
        raise ValueError("Pilot v2 requires the exact eight-example validation-only manifest from the v2 bundle")


def _verify_archived_run(
    predictions: Path, bundle: Path, seal_sha256: str | None, *, label: str, version: str, bundle_sha256: str,
) -> VerifiedRun:
    if not isinstance(seal_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", seal_sha256):
        raise ValueError(f"Provide the original {label} seal SHA-256")
    if file_digest(predictions.with_name("complete.json")) != seal_sha256:
        raise ValueError(f"{label} completion seal does not match the supplied SHA-256")
    content = bundle.read_bytes()
    if sha256(content).hexdigest() != bundle_sha256:
        raise ValueError(f"{label} requires the original {version} transfer bundle with its pinned SHA-256")
    prefix = PurePosixPath("HausaVision/src/hausavision")
    with TemporaryDirectory(prefix=f"hausavision-{version}-verifier-") as temporary:
        source = Path(temporary) / "src"
        with tarfile.open(fileobj=BytesIO(content), mode="r:gz") as archive:
            for member in archive.getmembers():
                path = PurePosixPath(member.name)
                if path.is_relative_to(prefix) and path.suffix == ".py":
                    if not member.isfile() or ".." in path.parts:
                        raise ValueError(f"Unexpected {version} verifier source member")
                    target = source / "hausavision" / path.relative_to(prefix)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as upstream, target.open("xb") as output:
                        output.write(upstream.read())
        result = subprocess.run(
            [sys.executable, "-I", "-c", _ARCHIVED_VERIFIER, str(source), str(predictions.resolve()), seal_sha256],
            check=False, capture_output=True, text=True, encoding="utf-8",
        )
    if result.returncode:
        raise ValueError(f"Archived {label} verification failed: {result.stderr.strip()}")
    return VerifiedRun(**json.loads(result.stdout))


def verify_qwen_v1(predictions: Path, bundle: Path, seal_sha256: str | None) -> VerifiedRun:
    """Use a checksum-pinned copy of the original verifier, with an explicit original seal."""
    verified = _verify_archived_run(predictions, bundle, seal_sha256, label="Qwen v1", version="v1",
                                    bundle_sha256=V1_BUNDLE_SHA256)
    snapshot = verified.manifest["snapshot"]
    study = snapshot["study"]
    from .models import SPECS

    if (
        snapshot["model"] != "qwen" or snapshot["configuration"]["mode"] != "development"
        or snapshot["configuration"]["split"] != "validation"
        or study["source_sha256"] != V1_SOURCE_SHA256 or study["configuration_sha256"] != V1_CONFIG_SHA256
        or study["inputs"] != {"manifest": PILOT_MANIFEST_SHA256} or study["plan_sha256"] != PILOT_COHORT_SHA256
        or study["checkpoints"]["qwen"] != {"id": SPECS["qwen"].checkpoint, "revision": SPECS["qwen"].revision}
        or study["checkpoints"]["gemma"] != {
            "id": "google/gemma-4-E4B-it", "revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        }
    ):
        raise ValueError("Historical evidence must be the original sealed Qwen development pilot")
    return verified


def archived_v2_snapshot(snapshot: dict) -> bool:
    """Recognize the original validation-only study before using archival source."""
    configuration, study = snapshot["configuration"], snapshot["study"]
    return (
        snapshot["model"] in ("qwen", "gemma", "internvl")
        and snapshot.get("approval") is None
        and configuration["mode"] == "development" and configuration["split"] == "validation"
        and study["source_sha256"] == V2_SOURCE_SHA256 and study["configuration_sha256"] == V2_CONFIG_SHA256
        and study["inputs"] == {"manifest": PILOT_MANIFEST_SHA256} and study["plan_sha256"] == PILOT_COHORT_SHA256
    )


def verify_pilot_v2_archive(predictions: Path, seal_sha256: str, snapshot: dict) -> VerifiedRun:
    """Replay only the original pinned pilot, without accepting changed extractor code."""
    if not archived_v2_snapshot(snapshot):
        raise ValueError("Historical replay requires the exact original validation-only v2 pilot")
    bundle = Path(__file__).resolve().parents[2] / V2_BUNDLE
    if not bundle.is_file():
        raise ValueError(f"Archived v2 verification requires the retained original transfer bundle at {bundle}")
    verified = _verify_archived_run(predictions, bundle, seal_sha256, label="development v2", version="v2",
                                    bundle_sha256=V2_BUNDLE_SHA256)
    if verified.manifest["snapshot"] != snapshot:
        raise ValueError("Archived validation run changed during verification")
    return verified


def verify_pilot_inputs(paths: list[Path], v1_bundle: Path | None, v1_seal_sha256: str | None):
    from .experiment import _source_digest

    if (v1_bundle is None) != (v1_seal_sha256 is None):
        raise ValueError("Supply both the original Qwen v1 transfer bundle and its seal")
    legacy_path = None
    if v1_bundle is not None:
        matches = [path for path in paths if file_digest(path.with_name("complete.json")) == v1_seal_sha256]
        if len(matches) != 1:
            raise ValueError("Supply exactly one pilot journal matching the specified Qwen v1 seal")
        legacy_path = matches[0]
    for path in paths:
        if path == legacy_path:
            yield path, verify_qwen_v1(path, v1_bundle, v1_seal_sha256), "qwen_v1_archived_verifier"
        else:
            run = verify_run(path)
            snapshot = run.manifest["snapshot"]
            archived = archived_v2_snapshot(snapshot) and snapshot["study"]["source_sha256"] != _source_digest()
            yield path, run, "v2_archived_verifier" if archived else "current_verifier"


def compare_pilots(
    config: RunConfig, paths: list[Path], *, v1_bundle: Path | None = None, v1_seal_sha256: str | None = None,
) -> dict:
    """Reconcile the exact development cohort while preserving each run's frozen study."""
    from .evaluation import evaluate_predictions, summarize_scores
    from .experiment import _study_fingerprint, make_plan

    if config.path.name != V2_CONFIG:
        raise ValueError("The pilot comparison requires configs/gpu-pilot-v2.toml")
    plan = make_plan(config)
    study = _study_fingerprint(plan)
    planned = {item.key: item.fields() for item in plan.items}
    if study["plan_sha256"] != PILOT_COHORT_SHA256 or plan.description()["counts_per_model"] != PILOT_COUNTS:
        raise ValueError("Revised pilot does not reproduce the original bilingual development cohort")
    runs, scores = {}, []
    for _, run, verification in verify_pilot_inputs(paths, v1_bundle, v1_seal_sha256):
        snapshot = run.manifest["snapshot"]
        original_study = snapshot["study"]
        model = snapshot["model"]
        counts = run.summary["by_condition"]
        if model in runs or model not in study["checkpoints"]:
            raise ValueError("Provide at most one accepted pilot attempt per selected model")
        if verification == "qwen_v1_archived_verifier":
            original = RunConfig(config.path, snapshot["configuration"])
            if (
                original.runtime_for("qwen") != config.runtime_for("qwen")
                or original.generation_for("qwen") != config.generation_for("qwen")
                or original_study["prompt_version"] != study["prompt_version"]
                or original_study["checkpoints"]["qwen"] != study["checkpoints"]["qwen"]
            ):
                raise ValueError("The archived Qwen checkpoint or execution protocol differs from pilot v2")
        else:
            matching_study = study
            if verification == "v2_archived_verifier":
                matching_study = study | {"source_sha256": V2_SOURCE_SHA256}
            if original_study != matching_study:
                raise ValueError("Pilot journals must match the exact v2 study")
        actual = {(row["condition"], row["sample_id"]): row for row in run.records}
        if (
            actual.keys() != planned.keys()
            or any({key: actual[slot][key] for key in item} != item for slot, item in planned.items())
            or set(counts) != set(PILOT_COUNTS)
            or any(row["ok"] + row["error"] != PILOT_COUNTS[key] or not row["usable"] for key, row in counts.items())
        ):
            raise ValueError("Pilot must match all 16 development slots and produce a usable answer in each language")
        runs[model] = {
            "verification": verification, "summary": run.summary, "execution": run.execution,
            "original_study": original_study,
        }
        scores.extend(evaluate_predictions(run.records))
    return {
        "schema_version": 1, "scope": "development_validation_pilot_only", "amendment": "gemma_e2b_pilot_v2",
        "revised_study": study, "revised_study_sha256": object_digest(study),
        "runs": runs, "models_pending": sorted(study["checkpoints"].keys() - runs.keys()),
        "lexical_metrics_descriptive_only": summarize_scores(scores),
    }
