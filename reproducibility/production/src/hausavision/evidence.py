"""Append-only prediction evidence and verification for sealed study runs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import canonical_json, file_digest, object_digest

RUN_SCHEMA = 2
SEAL_SCHEMA = 1
PREDICTIONS = "predictions.jsonl"
RUN_FILES = ("run.json", "execution.json", PREDICTIONS, "events.jsonl")
PRODUCTION = "pretrained_checkpoint"
FIXTURE = "software_fixture"


def json_document(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def publish_once(path: Path, payload: bytes) -> None:
    """Publish a fully written file atomically, with no replacement permitted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".publish-") as pending:
        pending.write(payload)
        pending.flush()
        os.fsync(pending.fileno())
        os.link(pending.name, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def append_jsonl(path: Path, records: list[dict]) -> None:
    if records:
        payload = "".join(canonical_json(record) + "\n" for record in records).encode("utf-8")
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "ab") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())


def load_json_bytes(path: Path) -> tuple[dict, str]:
    content = path.read_bytes()
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value, sha256(content).hexdigest()


def read_jsonl_bytes(path: Path, *, recover_tail: bool = False) -> tuple[list[dict], str | None]:
    if not path.exists():
        return [], None
    content = path.read_bytes()
    tail_digest = None
    if content and not content.endswith(b"\n"):
        if not recover_tail:
            raise ValueError(f"Unterminated evidence record in {path}")
        end = content.rfind(b"\n") + 1
        tail = content[end:]
        tail_digest = sha256(tail).hexdigest()
        preserved = path.parent / "recovery" / f"{path.name}.{tail_digest}.partial"
        try:
            publish_once(preserved, tail)
        except FileExistsError:
            if preserved.read_bytes() != tail:
                raise ValueError(f"Recovery evidence differs at {preserved}")
        with path.open("r+b") as handle:
            handle.truncate(end)
            handle.flush()
            os.fsync(handle.fileno())
        content = content[:end]
    entries = []
    for number, line in enumerate(content.split(b"\n")[:-1], 1):
        row = json.loads(line)
        if not isinstance(row, dict) or canonical_json(row).encode("utf-8") != line:
            raise ValueError(f"Noncanonical evidence record at {path}:{number}")
        entries.append(row)
    return entries, tail_digest


def entry_key(row: dict) -> tuple[str, str]:
    key = row["condition"], row["sample_id"]
    if not all(isinstance(value, str) and value for value in key):
        raise ValueError("Invalid condition or sample identifier in prediction evidence")
    return key


def prediction_identity(run_id: str, condition: str, sample_id: str) -> str:
    return object_digest([run_id, condition, sample_id])


def replay_answer(row: dict, *, fixture: bool) -> str:
    raw = row["raw_output"]
    extraction = row.get("extraction")
    if not isinstance(raw, str):
        raise ValueError("Raw generation must be archived as a string")
    if fixture and extraction is None:
        return raw
    from .models import extract_answer

    if not isinstance(extraction, dict) or extraction.get("model") != row["model"]:
        raise ValueError("Missing or mismatched model extraction provenance")
    return extract_answer(raw, extraction)


def _check_entry(row: dict, run_id: str, snapshot: dict, previous: str | None) -> None:
    key = entry_key(row)
    evidence_kind = snapshot["evidence_kind"]
    study, model = snapshot["study"], snapshot["model"]
    approval = snapshot.get("approval")
    checkpoint = study["checkpoints"][model]
    if (
        row["run_id"] != run_id or row["model"] != model or row["evidence_kind"] != evidence_kind
        or row["run_mode"] != snapshot["configuration"]["mode"]
        or row["checkpoint"] != checkpoint["id"] or row["model_revision"] != checkpoint["revision"]
        or row["manifest_sha256"] != study["inputs"]["manifest"]
        or row["approval_sha256"] != (approval["sha256"] if approval else None)
        or row["prompt_version"] != study["prompt_version"]
        or row["prediction_id"] != prediction_identity(run_id, *key)
        or row["previous_record_sha256"] != previous
    ):
        raise ValueError(f"Prediction provenance or journal chain mismatch for {key}")
    if row["status"] == "ok":
        if row.get("extraction") is not None and row["extraction"].get("thinking") != snapshot["configuration"]["generation"]["thinking"]:
            raise ValueError(f"Extraction reasoning mode does not match the frozen generation settings for {key}")
        if not isinstance(row["answer"], str) or row["answer"] != replay_answer(row, fixture=evidence_kind == FIXTURE):
            raise ValueError(f"Extracted answer does not replay from archived raw output for {key}")
    elif row["status"] == "error":
        if row["answer"] is not None or not row.get("stage"):
            raise ValueError(f"Invalid failed prediction for {key}")
    else:
        raise ValueError(f"Invalid terminal status for {key}")
    if row["record_sha256"] != object_digest({k: v for k, v in row.items() if k != "record_sha256"}):
        raise ValueError(f"Prediction record checksum mismatch for {key}")


@dataclass
class PredictionJournal:
    path: Path
    run_id: str
    snapshot: dict
    records: list[dict]
    recovered_tail: str | None

    @classmethod
    def read(cls, path: Path, run_id: str, snapshot: dict, *, recover_tail: bool = False):
        records, tail = read_jsonl_bytes(path, recover_tail=recover_tail)
        previous = None
        keys = set()
        for row in records:
            _check_entry(row, run_id, snapshot, previous)
            key = entry_key(row)
            if key in keys:
                raise ValueError(f"Duplicate prediction record {key}")
            keys.add(key)
            previous = row["record_sha256"]
        return cls(path, run_id, snapshot, records, tail)

    def append(self, records: list[dict]) -> None:
        previous = self.records[-1]["record_sha256"] if self.records else None
        pending = []
        keys = {entry_key(row) for row in self.records}
        for record in records:
            key = entry_key(record)
            if key in keys:
                raise ValueError(f"Prediction key already recorded {key}")
            keys.add(key)
            row = record | {
                "prediction_id": prediction_identity(self.run_id, *key),
                "previous_record_sha256": previous,
            }
            row["record_sha256"] = object_digest(row)
            _check_entry(row, self.run_id, self.snapshot, previous)
            pending.append(row)
            previous = row["record_sha256"]
        append_jsonl(self.path, pending)
        self.records.extend(pending)


def counts_by_condition(records: list[dict]) -> dict:
    counts: dict[str, Counter] = {}
    for row in records:
        group = counts.setdefault(row["condition"], Counter(ok=0, error=0, usable=0, truncated=0, empty=0))
        group[row["status"]] += 1
        if row["status"] == "ok":
            group["usable" if row["answer"].strip() else "empty"] += 1
            if row.get("finish_reason") == "length":
                group["truncated"] += 1
    return {condition: dict(count) for condition, count in counts.items()}


def expected_status(counts: dict) -> str:
    return "complete" if any(group["usable"] for group in counts.values()) else "no_usable_predictions"


def _validate_plan(records: list[dict], snapshot: dict) -> None:
    ordered = sorted(records, key=entry_key)
    if (
        not ordered or len(ordered) != snapshot["planned"]
        or object_digest([entry_key(row) for row in ordered]) != snapshot["prediction_keys_sha256"]
        or object_digest([{field: row[field] for field in snapshot["planned_record_fields"]} for row in ordered])
        != snapshot["planned_records_sha256"]
    ):
        raise ValueError("Sealed prediction records do not match the planned cohort")


@dataclass(frozen=True)
class VerifiedRun:
    manifest: dict
    execution: dict
    records: list[dict]
    summary: dict


def verify_run(predictions: Path, *, seal_sha256: str | None = None, allow_fixture: bool = False) -> VerifiedRun:
    """Validate a sealed run independently of CUDA, checkpoint weights, or the dataset."""
    from .experiment import _source_digest
    from .models import SPECS

    predictions = Path(predictions)
    directory = predictions.parent
    if predictions.name != PREDICTIONS:
        raise ValueError(f"Use the archived {PREDICTIONS} path within its run directory")
    seal, seal_digest = load_json_bytes(directory / "complete.json")
    if seal_sha256 is not None and seal_digest != seal_sha256:
        raise ValueError("Completion seal does not match the independently recorded SHA-256")
    if seal["schema_version"] != SEAL_SCHEMA or set(seal["file_sha256"]) != set(RUN_FILES):
        raise ValueError("Invalid completion seal schema or file inventory")
    for name, digest in seal["file_sha256"].items():
        if file_digest(directory / name) != digest:
            raise ValueError(f"Sealed file checksum mismatch for {name}")
    manifest, _ = load_json_bytes(directory / "run.json")
    snapshot = manifest["snapshot"]
    run_id = manifest["run_id"]
    if (
        snapshot["schema_version"] != RUN_SCHEMA or run_id != object_digest(snapshot)
        or run_id != seal["run_id"] or snapshot["evidence_kind"] != seal["evidence_kind"]
    ):
        raise ValueError("Run manifest does not match the completion seal")
    kind = snapshot["evidence_kind"]
    if kind != PRODUCTION and not (allow_fixture and kind == FIXTURE):
        raise ValueError("Software fixture or unknown evidence kind cannot enter scientific analysis")
    study, model = snapshot["study"], snapshot["model"]
    spec = SPECS[model]
    if study["checkpoints"][model] != {"id": spec.checkpoint, "revision": spec.revision}:
        raise ValueError("Checkpoint does not match the pinned model registry")
    if study["source_sha256"] != _source_digest():
        from .pilot_revision import archived_v2_snapshot, verify_pilot_v2_archive

        if kind == PRODUCTION and archived_v2_snapshot(snapshot):
            return verify_pilot_v2_archive(predictions, seal_digest, snapshot)
        raise ValueError("Current evidence verifier and extractor source differ from the recorded run source")
    configuration = snapshot["configuration"]
    if object_digest(configuration) != study["configuration_effective_sha256"]:
        raise ValueError("Run configuration does not match its recorded configuration fingerprint")
    approval = snapshot.get("approval")
    if configuration["mode"] == "confirmatory":
        if (
            not approval or approval["snapshot"]["study"] != study
            or sha256(json_document(approval["snapshot"])).hexdigest() != approval["sha256"]
        ):
            raise ValueError("Run approval does not match the frozen study")
        if kind == PRODUCTION and (
            not approval["snapshot"].get("decision_record_sha256")
            or set(approval["snapshot"].get("pilot_evidence", {})) != set(configuration["models"])
            or (approval["snapshot"]["analysis"]["run_test"] and not approval["snapshot"].get("calibration_record_sha256"))
        ):
            raise ValueError("Confirmatory approval is missing the decision record or full-checkpoint pilot evidence")
    elif approval is not None:
        raise ValueError("A nonconfirmatory run cannot include confirmatory approval")
    journal = PredictionJournal.read(predictions, run_id, snapshot)
    _validate_plan(journal.records, snapshot)
    by_condition = counts_by_condition(journal.records)
    if seal["counts_by_condition"] != by_condition or seal["terminal_records"] != len(journal.records) or seal["status"] != expected_status(by_condition):
        raise ValueError("Completion counts do not match terminal prediction records")
    execution, _ = load_json_bytes(directory / "execution.json")
    events, _ = read_jsonl_bytes(directory / "events.jsonl")
    if (
        any(row["execution"] != execution for row in journal.records)
        or not any(event.get("event") == "model_loaded" and event.get("execution") == execution for event in events)
        or not events or events[-1].get("event") != "run_completed"
        or events[-1].get("counts_by_condition") != by_condition
    ):
        raise ValueError("Execution metadata or events do not reconcile with sealed predictions")
    if any(file_digest(directory / name) != digest for name, digest in seal["file_sha256"].items()):
        raise ValueError("An archived file changed during evidence verification")
    return VerifiedRun(manifest, execution, journal.records, {
        "status": seal["status"], "run_id": run_id, "model": model,
        "run_mode": configuration["mode"], "evidence_kind": kind,
        "by_condition": by_condition, "seal_sha256": seal_digest,
    })
