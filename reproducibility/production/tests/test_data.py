"""Dataset preparation tests using synthetic images and QA rows only."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, PngImagePlugin
import pyarrow as pa
from pyarrow import parquet

from hausavision import data
from hausavision.release import file_sha256, parquet_schema


def fixture_png(color: str, label: str) -> bytes:
    output = BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("label", label)
    with Image.new("RGB", (2, 3), color) as image:
        image.save(output, format="PNG", pnginfo=metadata)
    return output.getvalue()


class DatasetTests(unittest.TestCase):
    def test_preparation_preserves_memberships_and_repairs_image_overlap(self):
        def row(qa_id, image):
            return {"qa_id": qa_id, "image": {"bytes": image, "path": f"{qa_id}.img"},
                    "ques_en": "What is shown?", "ans_en": "fixture", "ques_ha": "synthetic QA",
                    "ans_ha": "synthetic response"}

        rows = {
            "train": [row(1, fixture_png("white", "one")), row(2, None), row(3, b"bad"),
                      row(6, fixture_png("black", "six"))],
            "validation": [row(4, fixture_png("red", "four"))],
            "test": [row(5, fixture_png("white", "five"))],
        }
        with TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            shards, shas = {}, {}
            for split, examples in rows.items():
                path = temporary / f"{split}.parquet"
                parquet.write_table(pa.Table.from_pylist(examples, pa.schema(parquet_schema())), path)
                shards[split] = (path.name,)
                shas[path.name] = file_sha256(path)
            with patch.multiple(data, SHARDS=shards, SHARD_SHA256=shas,
                                EXPECTED_ROWS={split: len(items) for split, items in rows.items()}):
                paths = data.prepare_release(temporary, temporary / "out")
                again = data.prepare_release(temporary, temporary / "again")
                for key in paths:
                    self.assertEqual(paths[key].read_bytes(), again[key].read_bytes())
                with self.assertRaises(FileExistsError):
                    data.prepare_release(temporary, temporary / "out")

            official = data.load_manifest(paths["official"])
            candidate = data.load_manifest(paths["candidate"])
            self.assertEqual([item["qa_id"] for item in official], [1, 6, 4, 5])
            self.assertEqual([item["qa_id"] for item in candidate], [6, 4, 5])
            self.assertEqual(official[0]["image_id"], official[-1]["image_id"])
            self.assertNotEqual(official[0]["image_sha256"], official[-1]["image_sha256"])
            self.assertEqual(official[0]["category"], "what")
            excluded = {record["qa_id"]: record for record in map(json.loads, paths["excluded"].read_text().splitlines())}
            self.assertEqual(excluded[2]["reasons"], ["missing_image_bytes"])
            self.assertEqual(excluded[3]["reasons"], ["undecodable_image"])
            self.assertEqual(excluded[1]["retained_split"], "test")

            with data.load_image(candidate[-1], paths["candidate"]) as image:
                self.assertEqual((image.mode, image.size), ("RGB", (2, 3)))
            with self.assertRaisesRegex(ValueError, "unsafe relative image path"):
                data.load_image({**candidate[-1], "image_path": "../outside"}, paths["candidate"])
            corrupt = paths["candidate"].parent / candidate[-1]["image_path"]
            corrupt.write_bytes(b"unexpected content")
            with self.assertRaisesRegex(ValueError, "image file SHA-256 mismatch"):
                data.load_image(candidate[-1], paths["candidate"])
