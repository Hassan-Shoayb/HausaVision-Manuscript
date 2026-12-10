import io
from pathlib import Path
import tarfile

import pytest

from tools import confirmatory_transfer as transfer


def test_private_archive_inventory_and_restart(tmp_path):
    payload = tmp_path / "software-only.txt"
    payload.write_text("non-data transport verification only\n")
    archive = tmp_path / "transfer.tar.gz"
    files = {Path("payload.txt"): payload}
    scope = {"scope": transfer.SCOPE}

    digest = transfer.write_bundle(archive, files, scope)
    root = transfer.stage(archive, digest, tmp_path / "workspace")
    assert (root / "payload.txt").read_bytes() == payload.read_bytes()
    assert transfer.stage(archive, digest, tmp_path / "workspace") == root

    with pytest.raises(FileExistsError, match="already exists"):
        transfer.write_bundle(archive, files, scope)
    with pytest.raises(ValueError, match="archive SHA-256"):
        transfer.stage(archive, "0" * 64, tmp_path / "other")

    (root / "payload.txt").write_text("different staged bytes\n")
    with pytest.raises(ValueError, match="Staged file"):
        transfer.stage(archive, digest, tmp_path / "workspace")


def test_stage_refuses_entry_outside_known_root(tmp_path):
    archive = tmp_path / "transfer.tar.gz"
    with tarfile.open(archive, mode="w:gz") as tar:
        entry = tarfile.TarInfo("unrelated-root/payload.txt")
        entry.size = 1
        tar.addfile(entry, io.BytesIO(b"x"))

    workspace = tmp_path / "workspace"
    with pytest.raises(ValueError, match="Unexpected path"):
        transfer.stage(archive, transfer.digest(archive), workspace)
    assert list(workspace.iterdir()) == []


def test_software_approval_stops_before_dataset(tmp_path, monkeypatch):
    import hausavision.experiment as experiment

    def unexpected_plan(config):
        pytest.fail("Opened the private planning stage for a fixture approval")

    monkeypatch.setattr(experiment, "make_plan", unexpected_plan)
    approval = tmp_path / "fixture-approval.json"
    with pytest.raises(ValueError, match="approval and exact cohort"):
        transfer.approved_plan(tmp_path, approval, "0" * 64)

    approval.write_bytes(transfer.json_bytes({"schema_version": 2, "evidence_kind": "software_fixture"}))
    with pytest.raises(ValueError, match="recorded value"):
        transfer.approved_plan(tmp_path, approval, "0" * 64)
    with pytest.raises(ValueError, match="production approval"):
        transfer.approved_plan(tmp_path, approval, transfer.digest(approval))


def test_return_import_rejects_tampered_transport_and_incomplete_inventory(tmp_path, monkeypatch):
    from hausavision import evidence

    def unexpected_verify(*args, **kwargs):
        pytest.fail("Attempted to verify a journal despite an invalid results archive")

    monkeypatch.setattr(evidence, "verify_run", unexpected_verify)
    archive = tmp_path / "transport-test.tar.gz"
    receipt = tmp_path / "placeholder-receipt.json"
    approval = tmp_path / "placeholder-approval.json"
    approval.write_bytes(transfer.json_bytes({
        "evidence_kind": evidence.PRODUCTION, "protocol_revision": transfer.PROTOCOL_REVISION, "study": {},
    }))
    approval_sha = transfer.digest(approval)
    seal_sha = "1" * 64
    with tarfile.open(archive, mode="w:gz") as tar:
        entry = tarfile.TarInfo("qwen/run.json")
        entry.size = 2
        tar.addfile(entry, io.BytesIO(b"{}"))

    output = tmp_path / "returned"
    for archive_sha, error in [("2" * 64, "archive SHA-256"), (transfer.digest(archive), "exactly the five")]:
        receipt.write_bytes(transfer.json_bytes({
            "archive": archive.name, "archive_sha256": archive_sha, "seal_sha256": seal_sha,
            "approval_sha256": approval_sha, "model": "qwen", "study": {},
        }))
        with pytest.raises(ValueError, match=error):
            transfer.import_run(archive, receipt, archive_sha, seal_sha, approval, approval_sha, "qwen", output)
    assert list(output.iterdir()) == []
