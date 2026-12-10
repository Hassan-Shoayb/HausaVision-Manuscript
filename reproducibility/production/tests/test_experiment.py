"""Synthetic software fixtures for controls, failure persistence and resume."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pytest
from PIL import Image

from hausavision import cli
from hausavision.cli import main
from hausavision.config import canonical_json, file_digest, object_digest, read_config
from hausavision.data import MANIFEST_VERSION
from hausavision.evaluation import read_jsonl
from hausavision.evidence import verify_run
from hausavision.experiment import approve_plan, make_plan, run_experiment
from hausavision.models import InferenceOutput
from hausavision.release import REVISION, image_identity


@pytest.fixture
def synthetic_study(tmp_path):
    def create(*, mode="development", split="validation", batch=1, conditions=None):
        rows = []
        for index, color in enumerate(("navy", "red", "black"), 1):
            with Image.new("RGB", (4, 5), color) as image:
                buffer = BytesIO()
                image.save(buffer, format="PNG")
                image_id = image_identity(image)
            path = tmp_path / f"{index}.png"
            path.write_bytes(buffer.getvalue())
            rows.append({
                "manifest_version": MANIFEST_VERSION, "dataset_revision": REVISION,
                "qa_id": index, "source_split": split, "split": split, "image_id": image_id,
                "image_sha256": sha256(path.read_bytes()).hexdigest(), "image_path": path.name,
                "ques_en": "Synthetic question?", "ans_en": "Synthetic answer.",
                "ques_ha": "Tambayar gwaji?", "ans_ha": "Amsar gwaji.",
                "category": "other",
            })
        manifest = tmp_path / "fixture.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        (tmp_path / "provenance.json").write_text(json.dumps({
            "manifest_sha256": {"candidate": sha256(manifest.read_bytes()).hexdigest()},
            "included_rows": {"candidate": {split: len(rows)}},
            "dataset_revision": REVISION,
        }), encoding="utf-8")
        fields = conditions or ["english_image", "hausa_image", "hausa_text_only", "hausa_mismatched_image"]
        path = tmp_path / "config.toml"
        path.write_text(f"""
manifest = "fixture.jsonl"
mode = "{mode}"
split = "{split}"
models = ["qwen"]
conditions = {json.dumps(fields)}
batch_size = {batch}
""", encoding="utf-8")
        return read_config(path), rows
    return create


class SyntheticAdapter:
    device = "cpu"
    dtype = "float32"

    def __init__(self, *, interrupt_at=None, oom_batches=False):
        self.calls = 0
        self.interrupt_at = interrupt_at
        self.oom_batches = oom_batches
        self.closed = False

    def load(self):
        pass

    def generate(self, items, **kwargs):
        self.calls += 1
        if self.calls == self.interrupt_at:
            raise KeyboardInterrupt
        if self.oom_batches and len(items) > 1:
            raise RuntimeError("synthetic out of memory")
        return [
            InferenceOutput("Amsar gwaji." if "Hausa" in item.prompt else "Synthetic answer.",
                            "Amsar gwaji." if "Hausa" in item.prompt else "Synthetic answer.", 3, "eos")
            for item in items
        ]

    def close(self):
        self.closed = True


def expose_fixtures_only_in_test(monkeypatch):
    original = cli._predictions
    monkeypatch.setattr(cli, "_predictions",
                        lambda paths, *, confirmatory: original(paths, confirmatory=confirmatory, _allow_fixture=True))


def test_controls_resume_and_exports(synthetic_study, tmp_path, monkeypatch):
    config, _ = synthetic_study()
    plan = make_plan(config)
    assert len(plan.items) == 12
    assert all(item.image is None for item in plan.items if item.condition == "hausa_text_only")
    assert all(item.image["image_id"] != item.row["image_id"] for item in plan.items
               if item.condition == "hausa_mismatched_image")
    output = tmp_path / "runs"
    interrupted = SyntheticAdapter(interrupt_at=3)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(config, output, adapter_factory=lambda *_, **__: interrupted)
    prediction_path = output / "qwen" / "predictions.jsonl"
    assert interrupted.closed
    assert len(read_jsonl(prediction_path)) == 2
    with prediction_path.open("ab") as file:
        file.write(b'{"interrupted":')
    resumed = SyntheticAdapter()
    records = run_experiment(config, output, adapter_factory=lambda *_, **__: resumed)
    assert records[0]["resumed"] == 2
    assert records[0]["predictions"] == {"ok": 12}
    assert resumed.calls == 10 and resumed.closed
    assert len({(row["condition"], row["sample_id"]) for row in read_jsonl(prediction_path)}) == 12
    assert main(["evaluate", str(prediction_path), "--output", str(tmp_path / "scientific")]) == 2
    recovery = list((prediction_path.parent / "recovery").glob("predictions.jsonl.*.partial"))
    assert [path.read_bytes() for path in recovery] == [b'{"interrupted":']
    assert verify_run(prediction_path, allow_fixture=True).summary["evidence_kind"] == "software_fixture"
    expose_fixtures_only_in_test(monkeypatch)
    assert main(["evaluate", str(prediction_path), "--output", str(tmp_path / "scores")]) == 0
    assert (tmp_path / "scores" / "scores.csv").is_file()
    assert (tmp_path / "scores" / "artifact_manifest.json").is_file()
    assert main(["evaluate", str(prediction_path), "--output", str(tmp_path / "scores")]) == 2
    verified = read_jsonl(prediction_path)[0]
    example_ids = tmp_path / "examples.json"
    example_ids.write_text(json.dumps([verified["prediction_id"]]), encoding="utf-8")
    assert main(["figures", str(prediction_path), "--output", str(tmp_path / "figures"), "--replicates", "200",
                 "--example-ids", str(example_ids), "--dataset-manifest", str(config.file("manifest"))]) == 0
    artifact = tmp_path / "figures" / "private_qualitative_examples.json"
    assert json.loads(artifact.read_text())["examples"][0]["prediction_id"] == verified["prediction_id"]
    assert artifact.stat().st_mode & 0o777 == 0o600
    for extension in ("pdf", "svg", "png", "tex"):
        assert list((tmp_path / "figures").glob(f"*.{extension}"))


def test_oom_retries_one_item_without_changing_decoding(synthetic_study, tmp_path):
    config, _ = synthetic_study(batch=3, conditions=["english_image"])
    adapter = SyntheticAdapter(oom_batches=True)
    result = run_experiment(config, tmp_path / "runs", adapter_factory=lambda *_, **__: adapter)[0]
    predictions = read_jsonl(tmp_path / "runs/qwen/predictions.jsonl")
    assert result["predictions"] == {"ok": 3}
    assert {row["effective_batch_size"] for row in predictions} == {1}
    assert any(event["event"] == "oom_split_retry" for event in read_jsonl(tmp_path / "runs/qwen/events.jsonl"))


def test_confirmatory_requires_and_binds_approval(synthetic_study, tmp_path, monkeypatch):
    config, _ = synthetic_study(mode="confirmatory", split="test", conditions=["english_image", "hausa_image"])
    output = tmp_path / "runs"
    with pytest.raises(ValueError, match="requires an approval"):
        run_experiment(config, output)
    regulation = tmp_path / "statistics.toml"
    regulation.write_text("schema_version=1\nreplicates=200\nseed=42\nmin_clusters=2\nrun_test=false\n", encoding="utf-8")
    approval = tmp_path / "approval.json"
    approve_plan(make_plan(config), approval, researcher="synthetic-test-reviewer",
                 protocol_revision="software-test-only", analysis_plan=regulation, _software_fixture=True)
    assert run_experiment(config, output, approval=approval, adapter_factory=lambda *_, **__: SyntheticAdapter())[0]["status"] == "complete"
    expose_fixtures_only_in_test(monkeypatch)
    assert main(["analyze", str(output / "qwen/predictions.jsonl"), "--confirmatory",
                 "--output", str(tmp_path / "analysis")]) == 0
    prediction_path = output / "qwen/predictions.jsonl"
    original_log = prediction_path.read_text(encoding="utf-8")
    altered = read_jsonl(prediction_path)
    altered[0]["reference"] = "altered after approval"
    prediction_path.write_text("".join(json.dumps(row) + "\n" for row in altered), encoding="utf-8")
    assert main(["analyze", str(prediction_path), "--confirmatory", "--output", str(tmp_path / "altered")]) == 2
    with pytest.raises(ValueError, match="Sealed file checksum"):
        run_experiment(config, output, approval=approval, adapter_factory=lambda *_, **__: SyntheticAdapter())
    prediction_path.write_text(original_log, encoding="utf-8")
    (tmp_path / "1.png").write_bytes(b"synthetic damaged image")
    with pytest.raises(ValueError, match="image file SHA-256 mismatch"):
        run_experiment(config, output, approval=approval, adapter_factory=lambda *_, **__: SyntheticAdapter())
    config.path.write_text(config.path.read_text(encoding="utf-8") + "\nseed=17\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        run_experiment(read_config(config.path), output, approval=approval, adapter_factory=lambda *_, **__: SyntheticAdapter())


def test_image_disjoint_config_rejects_actual_overlap(synthetic_study):
    config, rows = synthetic_study()
    rows[1]["image_id"] = rows[0]["image_id"]
    rows[1]["split"] = "test"
    config.file("manifest").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="cross-split"):
        make_plan(config)


def test_confirmatory_rejects_edited_extracted_answer(synthetic_study, tmp_path, monkeypatch):
    """An edited answer fails the seal and also fails an independent raw-output replay."""
    config, _ = synthetic_study(mode="confirmatory", split="test", conditions=["english_image", "hausa_image"])
    regulation = tmp_path / "statistics.toml"
    regulation.write_text("schema_version=1\nreplicates=200\nseed=42\nmin_clusters=2\nrun_test=false\n", encoding="utf-8")
    approval = tmp_path / "approval.json"
    approve_plan(make_plan(config), approval, researcher="software-fixture", protocol_revision="fixture-only",
                 analysis_plan=regulation, _software_fixture=True)
    output = tmp_path / "runs"
    run_experiment(config, output, approval=approval, adapter_factory=lambda *_, **__: SyntheticAdapter())
    prediction_path = output / "qwen/predictions.jsonl"
    verified = verify_run(prediction_path, allow_fixture=True)
    altered = verified.records
    original_raw = altered[0]["raw_output"]
    altered[0]["answer"] = "A different answer"
    assert altered[0]["raw_output"] == original_raw
    prediction_path.write_text("".join(canonical_json(row) + "\n" for row in altered), encoding="utf-8")
    expose_fixtures_only_in_test(monkeypatch)
    assert main(["analyze", str(prediction_path), "--confirmatory", "--output", str(tmp_path / "analysis")]) == 2

    # Even regenerating the internal chain and seal does not make the forged extraction valid.
    previous = None
    for row in altered:
        row["previous_record_sha256"] = previous
        row.pop("record_sha256")
        row["record_sha256"] = previous = object_digest(row)
    prediction_path.write_text("".join(canonical_json(row) + "\n" for row in altered), encoding="utf-8")
    seal_path = prediction_path.with_name("complete.json")
    seal = json.loads(seal_path.read_text())
    seal["file_sha256"]["predictions.jsonl"] = file_digest(prediction_path)
    seal_path.write_text(json.dumps(seal), encoding="utf-8")
    with pytest.raises(ValueError, match="does not replay"):
        verify_run(prediction_path, allow_fixture=True)
    with pytest.raises(ValueError, match="independently recorded"):
        verify_run(prediction_path, allow_fixture=True, seal_sha256=verified.summary["seal_sha256"])


def test_zero_usable_terminal_rows_are_not_a_successful_run(synthetic_study, tmp_path):
    config, _ = synthetic_study(conditions=["english_image"])

    class BrokenAdapter(SyntheticAdapter):
        def generate(self, items, **kwargs):
            raise RuntimeError("synthetic inference failure")

    result = run_experiment(config, tmp_path / "run", adapter_factory=lambda *_, **__: BrokenAdapter())[0]
    assert result["status"] == "no_usable_predictions"
    assert result["by_condition"]["english_image"]["error"] == 3
    assert (tmp_path / "run/qwen/complete.json").is_file()


def test_successful_resume_never_rewrites_sealed_files(synthetic_study, tmp_path):
    config, _ = synthetic_study(conditions=["english_image"])
    path = tmp_path / "runs"
    run_experiment(config, path, adapter_factory=lambda *_, **__: SyntheticAdapter())
    files = {file: file.read_bytes() for file in (path / "qwen").iterdir() if file.suffix in {".json", ".jsonl"}}

    def unavailable(*args, **kwargs):
        pytest.fail("A sealed run must not load an adapter")

    result = run_experiment(config, path, adapter_factory=unavailable)[0]
    assert result["resumed"] == 3
    assert all(file.read_bytes() == value for file, value in files.items())


def test_source_drift_fails_even_with_intact_archive(synthetic_study, tmp_path, monkeypatch):
    config, _ = synthetic_study(conditions=["english_image"])
    run_experiment(config, tmp_path / "runs", adapter_factory=lambda *_, **__: SyntheticAdapter())
    path = tmp_path / "runs/qwen/predictions.jsonl"
    monkeypatch.setattr("hausavision.experiment._source_digest", lambda: "different")
    with pytest.raises(ValueError, match="source differ"):
        verify_run(path, allow_fixture=True)


def test_author_gate_rejects_a_sealed_software_pilot(synthetic_study, tmp_path):
    pilot, _ = synthetic_study(conditions=["english_image", "hausa_image"])
    run_experiment(pilot, tmp_path / "pilot", adapter_factory=lambda *_, **__: SyntheticAdapter())
    candidate, _ = synthetic_study(mode="confirmatory", split="test", conditions=["english_image", "hausa_image"])
    analysis = tmp_path / "candidate-analysis.toml"
    analysis.write_text("schema_version=1\nreplicates=200\nseed=2\nmin_clusters=2\nrun_test=false\n", encoding="utf-8")
    decision = tmp_path / "software-fixture-decision.txt"
    decision.write_text("Synthetic fixture only.", encoding="utf-8")
    output = tmp_path / "approval.json"
    with pytest.raises(ValueError, match="fixture"):
        approve_plan(make_plan(candidate), output, researcher="fixture", protocol_revision="fixture",
                     analysis_plan=analysis, decision_record=decision,
                     pilot_runs=[tmp_path / "pilot/qwen/predictions.jsonl"])
    assert not output.exists()


def test_significance_requires_calibration_record(synthetic_study, tmp_path):
    candidate, _ = synthetic_study(mode="confirmatory", split="test", conditions=["english_image", "hausa_image"])
    analysis = tmp_path / "candidate-analysis.toml"
    analysis.write_text("schema_version=1\nreplicates=200\nseed=2\nmin_clusters=2\nrun_test=true\n", encoding="utf-8")
    decision = tmp_path / "software-fixture-decision.txt"
    decision.write_text("Synthetic fixture only.", encoding="utf-8")
    output = tmp_path / "approval.json"
    with pytest.raises(ValueError, match="calibration"):
        approve_plan(make_plan(candidate), output, researcher="fixture", protocol_revision="fixture",
                     analysis_plan=analysis, decision_record=decision)
    assert not output.exists()
