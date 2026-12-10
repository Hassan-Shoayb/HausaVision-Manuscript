"""Regression tests for the release audit's grouping and integrity checks."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, PngImagePlugin
import pyarrow as pa
import pyarrow.parquet as pq

from tools import audit_havqa_release as audit


def png(comment: str) -> bytes:
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("comment", comment)
    output = BytesIO()
    with Image.new("RGB", (2, 3), "blue") as image:
        image.save(output, format="PNG", pnginfo=metadata)
    return output.getvalue()


class TestAuditRelease(unittest.TestCase):
    def test_counts_qa_rows_separately_from_images(self):
        def row(qa_id, data, path):
            return {
                "image": {"bytes": data, "path": path},
                "qa_id": qa_id,
                "ques_en": "Question?",
                "ans_en": "Answer.",
                "ques_ha": None if qa_id == 5 else "text",
                "ans_ha": " " if qa_id == 5 else "text",
            }

        first = png("first")
        second = png("second")
        examples = {
            "train": [row(1, first, "same"), row(2, first, "same")],
            "validation": [row(3, second, "different")],
            "test": [row(4, first, "same"), row(5, b"bad", None), row(6, None, None)],
        }
        shards = {split: (f"{split}.parquet",) for split in examples}
        row_counts = {split: len(rows) for split, rows in examples.items()}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            checksums = {}
            for split, rows in examples.items():
                filename = shards[split][0]
                shard = root / filename
                pq.write_table(pa.Table.from_pylist(rows, pa.schema(audit.SCHEMA)), shard)
                checksums[filename] = sha256(shard.read_bytes()).hexdigest()
            with patch.multiple(audit, SHARDS=shards, EXPECTED_ROWS=row_counts, SHARD_SHA256=checksums):
                report = audit.audit_release(root)
                checksums["train.parquet"] = "wrong checksum"
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    audit.audit_release(root)

        identities = report["identity_counts"]
        self.assertEqual(identities["qa_id"]["unique_all"], 6)
        self.assertEqual(identities["image_bytes"]["unique_all"], 3)
        self.assertEqual(identities["image_rgb"]["unique_all"], 1)
        self.assertEqual(
            identities["image_bytes"]["overlap"]["train/test"],
            {"shared_keys": 1, "train_rows": 2, "test_rows": 1},
        )
        self.assertEqual(identities["image_bytes"]["overlap"]["train/validation"]["shared_keys"], 0)
        self.assertEqual(identities["image_rgb"]["overlap"]["train/validation"]["shared_keys"], 1)
        self.assertEqual(identities["image_rgb"]["shared_with_other_splits"]["test"], {"shared_keys": 1, "rows": 1})
        self.assertEqual(identities["image_bilingual_qa"]["overlap"]["train/validation"]["shared_keys"], 1)
        self.assertEqual(
            report["splits"]["test"]["issues"],
            {
                "null_ques_ha": 1,
                "blank_ans_ha": 1,
                "missing_image_path": 2,
                "missing_image_bytes": 1,
                "undecodable_image": 1,
            },
        )
