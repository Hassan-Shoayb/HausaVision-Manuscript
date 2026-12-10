"""Controlled experiment construction, pinned run provenance, and durable prediction storage."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
from typing import Any

from .config import RunConfig, file_digest, object_digest
from .evidence import (
    FIXTURE, PREDICTIONS, PRODUCTION, RUN_FILES, RUN_SCHEMA, SEAL_SCHEMA, PredictionJournal,
    append_jsonl as _append, counts_by_condition, entry_key, expected_status, json_document,
    load_json_bytes, publish_once, read_jsonl_bytes, replay_answer, verify_run,
)

PROMPT_VERSION = "concise-v1"


def prompt_for(question: str, language: str, has_image: bool) -> str:
    language_name = {"en": "English", "ha": "Hausa"}[language]
    task = "Answer the question using the provided image." if has_image else "Answer the question."
    return f"{task} Respond briefly in {language_name}. Provide only the final answer. Question: {question}"


@dataclass(frozen=True)
class Item:
    row: dict
    condition: str
    question: str
    requested_language: str
    image: dict | None
    variant: dict | None = None
    translation: dict | None = None

    @property
    def sample_id(self) -> str:
        return str(self.variant["variant_id"]) if self.variant else str(self.row["qa_id"])

    @property
    def key(self) -> tuple[str, str]:
        return self.condition, self.sample_id

    def fields(self) -> dict:
        row = self.row
        return {
            "condition": self.condition,
            "sample_id": self.sample_id,
            "qa_id": row["qa_id"],
            "image_id": row["image_id"],
            "presented_image_id": self.image["image_id"] if self.image else None,
            "source_split": row["source_split"],
            "split": row["split"],
            "dataset_revision": row["dataset_revision"],
            "category": row["category"],
            "question": self.question,
            "input_language": "en" if self.condition in ("english_image", "english_question_hausa_answer", "translation_pivot") else "ha",
            "requested_language": self.requested_language,
            "reference": row[f"ans_{self.requested_language}"],
            "variant_type": self.variant.get("variant_type") if self.variant else None,
            "severity": self.variant.get("severity") if self.variant else None,
            "validation_status": "validated" if self.variant else None,
            "variant_provenance": self.variant,
            "translation_provenance": self.translation,
            "prompt": prompt_for(self.question, self.requested_language, self.image is not None),
        }


@dataclass(frozen=True)
class Plan:
    config: RunConfig
    manifest: Path
    inputs: dict[str, str]
    items: tuple[Item, ...]

    def description(self) -> dict:
        return {
            "mode": self.config.mode,
            "models": self.config.values["models"],
            "counts_per_model": dict(Counter(item.condition for item in self.items)),
            "input_sha256": self.inputs,
            "plan_sha256": object_digest([item.fields() for item in self.items]),
        }


def _image_derangement(rows: list[dict], seed: int) -> dict:
    images = {}
    for row in rows:
        images.setdefault(row["image_id"], row)
    keys = sorted(images)
    if len(keys) < 2:
        raise ValueError("Mismatched-image control requires at least two image groups in the split")
    random.Random(seed).shuffle(keys)
    return {key: images[keys[(index + 1) % len(keys)]] for index, key in enumerate(keys)}


def _read_translation(path: Path, rows: dict) -> dict:
    translated = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            entry = json.loads(line)
            qa_id = entry["qa_id"]
            if qa_id in translated or qa_id not in rows:
                raise ValueError(f"Unexpected or duplicate translation QA ID {qa_id}")
            if (
                entry.get("source_question_ha") != rows[qa_id]["ques_ha"]
                or not isinstance(entry.get("question_en"), str)
                or not entry["question_en"].strip()
                or entry.get("source_kind") != "machine_translation"
                or not entry.get("source_id")
                or not entry.get("source_revision")
            ):
                raise ValueError(f"Invalid translation provenance for {qa_id}")
            translated[qa_id] = entry
    return translated


def make_plan(config: RunConfig) -> Plan:
    from . import annotations, data
    from .pilot_revision import check_pilot_config

    manifest = config.file("manifest")
    assert manifest is not None
    check_pilot_config(config, manifest)
    inputs = {"manifest": file_digest(manifest)}
    rows = data.load_manifest(manifest)
    values = config.values
    if config.mode == "confirmatory":
        provenance_path = data.manifest_paths(manifest.parent)["provenance"]
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if (
            provenance.get("manifest_sha256", {}).get("candidate") != inputs["manifest"]
            or provenance.get("included_rows", {}).get("candidate") != dict(Counter(row["split"] for row in rows))
            or {row["dataset_revision"] for row in rows} != {provenance.get("dataset_revision")}
        ):
            raise ValueError("Confirmatory manifest must match the prepared candidate dataset provenance")
        inputs["dataset_provenance"] = file_digest(provenance_path)
    image_splits = {}
    by_id = {}
    for row in rows:
        image_splits.setdefault(row["image_id"], set()).add(row["split"])
        if row["qa_id"] in by_id:
            raise ValueError(f"Duplicate manifest QA ID {row['qa_id']}")
        by_id[row["qa_id"]] = row
    if values["dataset_mode"] == "image_disjoint" and any(len(splits) > 1 for splits in image_splits.values()):
        raise ValueError("Image-disjoint manifest contains cross-split image groups")
    if values["dataset_mode"] == "official" and any(row["split"] != row["source_split"] for row in rows):
        raise ValueError("Official evaluation cannot reassign the publisher's splits")
    split_rows = [row for row in rows if row["split"] == values["split"]]
    if not split_rows:
        raise ValueError("Selected split has no usable records")
    split_rows.sort(key=lambda row: row["qa_id"])
    selected = split_rows
    if values.get("limit") is not None:
        selected = random.Random(values["seed"]).sample(split_rows, min(values["limit"], len(split_rows)))
        selected.sort(key=lambda row: row["qa_id"])
    selected_ids = {row["qa_id"] for row in selected}
    conditions = values["conditions"]
    variants = []
    if "hausa_variant" in conditions:
        variant_path = config.file("variants")
        if variant_path is None:
            raise ValueError("hausa_variant needs a reviewed annotation ledger")
        inputs["variants"] = file_digest(variant_path)
        types = values.get("variant_types")
        variants = [
            variant for variant in annotations.load_approved_variants(
                variant_path, rows, confirmatory_manifest_sha256=inputs["manifest"] if config.mode == "confirmatory" else None,
                review_protocol=values.get("variant_review"),
            )
            if variant["qa_id"] in selected_ids and (types is None or variant["variant_type"] in types)
        ]
        if not variants:
            raise ValueError("No approved variants match the selected cohort and variant types")
    translations = {}
    if "translation_pivot" in conditions:
        translation_path = config.file("translation")
        if translation_path is None:
            raise ValueError("translation_pivot needs an explicit translation artifact")
        inputs["translation"] = file_digest(translation_path)
        translations = _read_translation(translation_path, by_id)
        if selected_ids - translations.keys():
            raise ValueError("Translation artifact does not cover the whole selected cohort")
    mismatches = _image_derangement(split_rows, values["seed"]) if "hausa_mismatched_image" in conditions else {}
    items = []
    modes = {
        "english_image": ("en", "en"),
        "hausa_image": ("ha", "ha"),
        "hausa_text_only": ("ha", "ha"),
        "hausa_mismatched_image": ("ha", "ha"),
        "hausa_question_english_answer": ("ha", "en"),
        "english_question_hausa_answer": ("en", "ha"),
    }
    for condition in conditions:
        if condition == "hausa_variant":
            for variant in sorted(variants, key=lambda record: record["variant_id"]):
                row = by_id[variant["qa_id"]]
                items.append(Item(row, condition, variant["question"], "ha", row, variant=variant))
            continue
        for row in selected:
            image = row
            if condition == "hausa_text_only":
                image = None
            elif condition == "hausa_mismatched_image":
                image = mismatches[row["image_id"]]
            if condition == "translation_pivot":
                translation = translations[row["qa_id"]]
                items.append(Item(row, condition, translation["question_en"], "en", row, translation=translation))
            else:
                question_language, response_language = modes[condition]
                items.append(Item(row, condition, row[f"ques_{question_language}"], response_language, image))
    if len({item.key for item in items}) != len(items):
        raise ValueError("Experiment plan contains duplicate planned keys")
    plan = Plan(config, manifest, inputs, tuple(items))
    if config.mode == "confirmatory":
        confirmatory_comparisons(plan)
    return plan


def _source_digest() -> str:
    path = Path(__file__).parent
    return object_digest({file.relative_to(path).as_posix(): file_digest(file) for file in sorted(path.rglob("*.py"))})


def _study_fingerprint(plan: Plan) -> dict:
    from .models import SPECS

    return {
        "configuration_sha256": file_digest(plan.config.path),
        "configuration_effective_sha256": object_digest(plan.config.values),
        "inputs": plan.inputs,
        "plan_sha256": plan.description()["plan_sha256"],
        "source_sha256": _source_digest(),
        "checkpoints": {
            key: {"id": SPECS[key].checkpoint, "revision": SPECS[key].revision} for key in plan.config.values["models"]
        },
        "prompt_version": PROMPT_VERSION,
    }


def _time() -> str:
    return datetime.now(timezone.utc).isoformat()


def confirmatory_comparisons(plan: Plan) -> list[dict]:
    """Freeze the primary comparison family for exactly the declared conditions."""
    from .evaluation import canonical_variant
    from .statistics import DEFAULT_COMPARISONS

    conditions = set(plan.config.values["conditions"])
    if not {"english_image", "hausa_image"} <= conditions:
        raise ValueError("A confirmatory study requires both image-language baselines")
    if "hausa_variant" not in conditions:
        return [dict(DEFAULT_COMPARISONS[0])]
    declared = {canonical_variant(kind) for kind in plan.config.values.get("variant_types", ())}
    if not declared:
        raise ValueError("Declare the confirmatory variant types explicitly")
    supported = {row["variant_type"] for row in DEFAULT_COMPARISONS if row.get("variant_type")}
    if declared - supported:
        raise ValueError("Use separate exploratory plans for non-primary variant types")
    available = {canonical_variant(item.variant["variant_type"]) for item in plan.items if item.variant}
    if declared - available:
        raise ValueError(f"No approved eligible variants for primary types {sorted(declared - available)}")
    comparisons = [dict(row) for row in DEFAULT_COMPARISONS if row.get("variant_type") in declared | {None}]
    if plan.config.values.get("variant_review") == "two_author_exploratory":
        for comparison in comparisons:
            comparison.pop("semantic", None)
    return comparisons


def _pilot_evidence(
    plan: Plan, paths: list[Path], *, qwen_v1_bundle: Path | None = None, qwen_v1_seal_sha256: str | None = None,
) -> dict:
    from .pilot_revision import PILOT_COHORT_SHA256, PILOT_MANIFEST_SHA256, V2_CONFIG_SHA256, verify_pilot_inputs

    pilots = {}
    holdout_images = {item.row["image_id"] for item in plan.items}
    for path, verified, verification in verify_pilot_inputs(paths, qwen_v1_bundle, qwen_v1_seal_sha256):
        snapshot = verified.manifest["snapshot"]
        model = snapshot["model"]
        counts = verified.summary["by_condition"]
        configuration = snapshot["configuration"]
        if (
            model in pilots or model not in plan.config.values["models"]
            or configuration["mode"] != "development" or configuration["split"] != "validation"
            or configuration["dataset_mode"] != "image_disjoint"
            or verified.summary["status"] != "complete"
            or not all(counts.get(condition, {}).get("usable", 0) for condition in ("english_image", "hausa_image"))
            or any(row["dataset_revision"] != plan.items[0].row["dataset_revision"] or row["split"] != "validation"
                   or row["image_id"] in holdout_images or row["presented_image_id"] in holdout_images
                   for row in verified.records)
        ):
            raise ValueError(f"Pilot is not eligible bilingual, image-disjoint development evidence: {path}")
        if qwen_v1_bundle is not None and verification != "qwen_v1_archived_verifier" and (
            snapshot["study"]["configuration_sha256"] != V2_CONFIG_SHA256
            or snapshot["study"]["plan_sha256"] != PILOT_COHORT_SHA256
            or snapshot["study"]["inputs"] != {"manifest": PILOT_MANIFEST_SHA256}
        ):
            raise ValueError("When carrying Qwen v1 forward, the other pilot journals must come from the frozen v2 plan")
        runtime = plan.config.runtime_for(model)
        pilot_dtype = verified.execution.get("dtype", "").removeprefix("torch.")
        if runtime["dtype"] != pilot_dtype or runtime["quantization"] != configuration_runtime(configuration, model).get("quantization"):
            raise ValueError(f"Final configuration for {model} must explicitly match the pilot-tested dtype and quantization")
        pilots[model] = {"run_id": verified.summary["run_id"], "seal_sha256": verified.summary["seal_sha256"],
                         "by_condition": counts, "execution": verified.execution, "verification": verification,
                         "original_study": snapshot["study"]}
    if set(pilots) != set(plan.config.values["models"]):
        raise ValueError("Approval requires a sealed, successful bilingual validation pilot for every selected checkpoint")
    return pilots


def configuration_runtime(configuration: dict, model: str) -> dict:
    return configuration | configuration.get("model_runtime", {}).get(model, {})


def approve_plan(
    plan: Plan, output: Path, *, researcher: str, protocol_revision: str, analysis_plan: Path,
    pilot_runs: list[Path] | None = None, decision_record: Path | None = None,
    calibration_record: Path | None = None, qwen_v1_bundle: Path | None = None, qwen_v1_seal_sha256: str | None = None,
    _software_fixture: bool = False,
) -> dict:
    from .config import read_analysis_plan

    if plan.config.mode != "confirmatory" or not researcher.strip() or not protocol_revision.strip():
        raise ValueError("Approval needs a confirmatory plan, a researcher ID and a frozen protocol revision")
    analysis_bytes = analysis_plan.read_bytes()
    analysis = read_analysis_plan(analysis_plan)
    if analysis_bytes != analysis_plan.read_bytes():
        raise ValueError("Analysis plan changed while it was being read")
    if not _software_fixture and (decision_record is None or not decision_record.read_text(encoding="utf-8").strip()):
        raise ValueError("Record actual author decisions and prior-exposure review before approving the study")
    if not _software_fixture and analysis["run_test"] and (
        calibration_record is None or not calibration_record.read_text(encoding="utf-8").strip()
    ):
        raise ValueError("Significance testing requires an archived development calibration and author decision")
    approval = {
        "schema_version": 2,
        "evidence_kind": FIXTURE if _software_fixture else PRODUCTION,
        "researcher": researcher,
        "protocol_revision": protocol_revision,
        "approved_at": _time(),
        "study": _study_fingerprint(plan),
        "analysis": analysis,
        "analysis_plan_sha256": sha256(analysis_bytes).hexdigest(),
        "comparisons": confirmatory_comparisons(plan),
        "decision_record_sha256": file_digest(decision_record) if decision_record else None,
        "calibration_record_sha256": file_digest(calibration_record) if calibration_record else None,
        "pilot_evidence": {} if _software_fixture else _pilot_evidence(
            plan, pilot_runs or [], qwen_v1_bundle=qwen_v1_bundle, qwen_v1_seal_sha256=qwen_v1_seal_sha256,
        ),
    }
    publish_once(output, json_document(approval))
    return approval


def _validate_approval(plan: Plan, approval: Path | None, kind: str) -> dict | None:
    if plan.config.mode != "confirmatory":
        if approval is not None:
            raise ValueError("Approval files apply only to confirmatory runs")
        return None
    if approval is None:
        raise ValueError("Confirmatory run requires an approval file for this exact plan")
    content, digest = load_json_bytes(approval)
    if (
        content.get("schema_version") != 2 or content.get("evidence_kind") != kind
        or content.get("study") != _study_fingerprint(plan) or content.get("comparisons") != confirmatory_comparisons(plan)
        or not content.get("researcher") or not content.get("protocol_revision") or not content.get("approved_at")
        or not content.get("analysis") or not content.get("analysis_plan_sha256")
        or sha256(json_document(content)).hexdigest() != digest
        or (kind == PRODUCTION and (not content.get("decision_record_sha256")
                                    or (content["analysis"]["run_test"] and not content.get("calibration_record_sha256"))
                                    or set(content.get("pilot_evidence", {})) != set(plan.config.values["models"])))
    ):
        raise ValueError("Approval does not match the frozen inputs, code and checkpoints")
    return {"sha256": digest, "snapshot": content}


@contextmanager
def _locked_directory(path: Path) -> Iterator[None]:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (path / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A worker already holds this run directory {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _git_metadata() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        changed = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
        return {"commit": commit, "dirty": bool(changed)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _runtime_metadata() -> dict:
    versions = {}
    for distribution in importlib.metadata.distributions():
        if name := distribution.metadata.get("Name"):
            versions[name.casefold()] = distribution.version
    flags = ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTHONHASHSEED", "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG")
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions,
            "runtime_flags": {flag: os.environ.get(flag) for flag in flags}}


def _safe_error(error: Exception) -> str:
    text = re.sub(r"hf_[A-Za-z0-9]+", "[redacted]", str(error))
    return re.sub(r"(https?://[^\s?]+)\?[^\s]+", r"\1?[redacted]", text)[:2000]


def run_experiment(
    config: RunConfig,
    output_root: Path,
    *,
    model: str | None = None,
    approval: Path | None = None,
    adapter_factory: Callable[..., Any] | None = None,
) -> list[dict]:
    """Run one model at a time and resume missing keys under the exact stored configuration."""
    from .models import create_adapter

    plan = make_plan(config)
    kind = FIXTURE if adapter_factory is not None else PRODUCTION
    approval_record = _validate_approval(plan, approval, kind)
    if config.mode == "confirmatory":
        from .data import load_image

        images = {item.image["image_path"]: item.image for item in plan.items if item.image}
        for row in images.values():
            with load_image(row, plan.manifest):
                pass
    model_keys = [model] if model is not None else config.values["models"]
    if not all(key in config.values["models"] for key in model_keys):
        raise ValueError("Requested model is absent from the frozen configuration")
    fingerprint = _study_fingerprint(plan)
    factory = adapter_factory or create_adapter
    results = []
    for key in model_keys:
        path = output_root / key
        with _locked_directory(path):
            results.append(_run_model(plan, path, key, fingerprint, approval_record, factory, kind))
    return results


def _seed_runtime(seed: int) -> None:
    random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def _memory(device: str = "auto", *, reset_peak: bool = False) -> dict:
    from .models import cuda_memory

    return cuda_memory(device, reset_peak=reset_peak)


def _run_model(plan, path, model, fingerprint, approval_record, factory, kind) -> dict:
    config = plan.config
    values = config.values
    runtime = config.runtime_for(model)
    planned = {item.key: item.fields() for item in plan.items}
    snapshot = {
        "schema_version": RUN_SCHEMA, "evidence_kind": kind,
        "study": fingerprint, "configuration": values, "model": model, "approval": approval_record,
        "runtime": _runtime_metadata(), "planned": len(planned),
        "prediction_keys_sha256": object_digest(sorted(planned)),
        "planned_record_fields": sorted(next(iter(planned.values()))),
        "planned_records_sha256": object_digest([planned[key] for key in sorted(planned)]),
    }
    run_id = object_digest(snapshot)
    manifest_path, predictions, events = path / "run.json", path / PREDICTIONS, path / "events.jsonl"
    if (path / "complete.json").exists():
        verified = verify_run(predictions, allow_fixture=kind == FIXTURE)
        if verified.manifest["snapshot"] != snapshot:
            raise ValueError(f"Run configuration or software changed for {path}; choose a new output directory")
        return _run_summary(path, verified.records, verified.summary, resumed=len(planned))

    if manifest_path.exists():
        saved, _ = load_json_bytes(manifest_path)
        if saved.get("snapshot") != snapshot or saved.get("run_id") != run_id:
            raise ValueError(f"Run configuration, software or evidence schema changed for {path}; use a new directory")
    elif any((path / name).exists() for name in RUN_FILES if name != "run.json"):
        raise ValueError(f"Prediction evidence has no run manifest at {path}")
    else:
        publish_once(manifest_path, json_document({
            "run_id": run_id, "snapshot": snapshot, "git": _git_metadata(), "started_at": _time(),
        }))

    _, event_tail = read_jsonl_bytes(events, recover_tail=True)
    journal = PredictionJournal.read(predictions, run_id, snapshot, recover_tail=True)
    for filename, tail in (("events.jsonl", event_tail), (PREDICTIONS, journal.recovered_tail)):
        if tail:
            _append(events, [{"time": _time(), "event": "uncommitted_tail_preserved", "file": filename, "sha256": tail}])
    completed = set()
    for row in journal.records:
        key = entry_key(row)
        if key not in planned or any(row.get(field) != value for field, value in planned[key].items()):
            raise ValueError(f"Persisted item metadata changed for {key}")
        completed.add(key)
    remaining = [item for item in plan.items if item.key not in completed]
    common = {
        "run_id": run_id, "run_mode": config.mode, "model": model, "evidence_kind": kind,
        "checkpoint": fingerprint["checkpoints"][model]["id"],
        "model_revision": fingerprint["checkpoints"][model]["revision"],
        "manifest_sha256": plan.inputs["manifest"], "approval_sha256": approval_record["sha256"] if approval_record else None,
        "prompt_version": PROMPT_VERSION,
    }
    if remaining:
        adapter = None
        try:
            _seed_runtime(values["seed"])
            adapter = factory(model, device=runtime["device"], dtype=runtime["dtype"], quantization=runtime["quantization"])
            adapter.load()
            resolved = {
                key: str(getattr(adapter, key))
                for key in ("device", "dtype", "quantization") if getattr(adapter, key, None) is not None
            }
            execution = resolved | {"accelerator": _accelerator_identity()}
            execution_path = path / "execution.json"
            if execution_path.exists():
                saved_execution, _ = load_json_bytes(execution_path)
                if saved_execution != execution:
                    raise ValueError(f"Resolved hardware or model execution settings changed for {path}")
            else:
                publish_once(execution_path, json_document(execution))
            _append(events, [{"time": _time(), "event": "model_loaded", "execution": execution,
                              "memory": _memory(resolved.get("device", "auto"))}])
            common |= {"execution": execution}
        except Exception as exc:
            _append(events, [{"time": _time(), "event": "model_load_error", "error_type": type(exc).__name__,
                              "error": _safe_error(exc)}])
            if adapter is not None:
                adapter.close()
            return _run_summary(path, journal.records, {
                "model": model, "run_id": run_id, "status": "load_error", "error": _safe_error(exc),
                "by_condition": counts_by_condition(journal.records),
            }, planned=len(planned), resumed=len(completed))

        try:
            batch_size = runtime["batch_size"]
            for start in range(0, len(remaining), batch_size):
                _execute_batch(adapter, remaining[start:start + batch_size], plan, common, journal, events)
        finally:
            adapter.close()
    if len(journal.records) != len(planned):
        raise RuntimeError("Run ended with missing prediction keys")
    counts = counts_by_condition(journal.records)
    event_rows, _ = read_jsonl_bytes(events)
    if not event_rows or event_rows[-1].get("event") != "run_completed":
        _append(events, [{"time": _time(), "event": "run_completed", "counts_by_condition": counts}])
    seal = {
        "schema_version": SEAL_SCHEMA, "run_id": run_id, "evidence_kind": kind,
        "file_sha256": {name: file_digest(path / name) for name in RUN_FILES},
        "terminal_records": len(journal.records), "counts_by_condition": counts, "status": expected_status(counts),
    }
    publish_once(path / "complete.json", json_document(seal))
    verified = verify_run(predictions, allow_fixture=kind == FIXTURE)
    return _run_summary(path, verified.records, verified.summary, resumed=len(completed))


def _run_summary(path, records, summary, *, resumed, planned=None):
    return summary | {"path": str(path), "planned": len(records) if planned is None else planned,
                      "resumed": resumed, "predictions": dict(Counter(row["status"] for row in records))}


def _accelerator_identity() -> dict:
    try:
        import torch
    except ImportError:
        return {"torch": None}
    return {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "devices": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        "mps": torch.backends.mps.is_available(),
    }


def _is_oom(exc: Exception) -> bool:
    message = str(exc).casefold()
    return "outofmemory" in type(exc).__name__.casefold() or "out of memory" in message or "mps backend out of memory" in message


def _execute_batch(adapter, batch, plan, common, journal, events) -> None:
    from time import perf_counter

    from . import data
    from .models import InferenceInput

    ready = []
    failures = []
    for item in batch:
        try:
            image = data.load_image(item.image, plan.manifest) if item.image else None
        except (OSError, ValueError) as exc:
            if plan.config.mode == "confirmatory":
                for _, entry in ready:
                    if entry.image is not None:
                        entry.image.close()
                _append(events, [{"time": _time(), "event": "input_integrity_error", "sample_id": item.sample_id,
                                  "error": _safe_error(exc)}])
                raise RuntimeError("Confirmatory run halted on an invalid input image") from exc
            failures.append(_failure(item, common, exc, "input_error"))
            continue
        ready.append((item, InferenceInput(prompt_for(item.question, item.requested_language, image is not None), image)))
    journal.append(failures)
    if not ready:
        return

    generation = plan.config.generation_for(common["model"])
    if generation["do_sample"]:
        seed_material = [plan.config.values["seed"], common["model"], *ready[0][0].key]
        _seed_runtime(int(object_digest(seed_material)[:8], 16))
    memory_device = common["execution"].get("device", "auto")
    _memory(memory_device, reset_peak=True)
    start = perf_counter()
    failure = None
    try:
        outputs = adapter.generate([entry for _, entry in ready], **generation)
        if len(outputs) != len(ready):
            raise RuntimeError(f"Adapter returned {len(outputs)} outputs for {len(ready)} inputs")
    except Exception as exc:
        failure = (type(exc).__name__, _safe_error(exc), _is_oom(exc))
    finally:
        for _, entry in ready:
            if entry.image is not None:
                entry.image.close()
    elapsed = perf_counter() - start
    if failure is not None:
        failure_type, error, is_oom = failure
        if is_oom and len(ready) > 1:
            import gc

            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except ImportError:
                pass
            _append(events, [{"time": _time(), "event": "oom_split_retry", "batch_size": len(ready), "error": error}])
            retry_items = [item for item, _ in ready]
            middle = len(retry_items) // 2
            _execute_batch(adapter, retry_items[:middle], plan, common, journal, events)
            _execute_batch(adapter, retry_items[middle:], plan, common, journal, events)
        else:
            journal.append([
                item.fields() | common | {
                    "status": "error", "stage": "out_of_memory" if is_oom else "generation_error",
                    "error_type": failure_type, "error": error, "answer": None, "raw_output": None,
                    "batch_elapsed_seconds": elapsed, "effective_batch_size": len(ready), "timestamp": _time(),
                }
                for item, _ in ready
            ])
        return
    memory = _memory(memory_device)
    elapsed = perf_counter() - start
    records = []
    for (item, _), result in zip(ready, outputs, strict=True):
        row = item.fields() | common | {
            "status": "ok", "raw_output": result.raw_output, "extraction": result.extraction,
            "answer": result.answer, "generated_tokens": result.generated_tokens, "finish_reason": result.finish_reason,
            "batch_elapsed_seconds": elapsed, "effective_batch_size": len(ready), "memory": memory, "timestamp": _time(),
        }
        try:
            if result.answer != replay_answer(row, fixture=common["evidence_kind"] == FIXTURE):
                raise ValueError("Adapter answer differs from replay of archived raw generation")
        except (TypeError, ValueError, KeyError) as exc:
            row.update(status="error", answer=None, stage="extraction_error",
                       error_type=type(exc).__name__, error=_safe_error(exc))
        records.append(row)
    journal.append(records)


def _failure(item: Item, common: dict, exc: Exception, stage: str) -> dict:
    return item.fields() | common | {
        "status": "error", "stage": stage, "error_type": type(exc).__name__, "error": _safe_error(exc),
        "answer": None, "raw_output": None, "timestamp": _time(),
    }
