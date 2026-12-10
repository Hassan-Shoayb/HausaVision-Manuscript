#!/usr/bin/env python3
"""Audit the HaVQA Hugging Face release from locally downloaded Parquet files."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from platform import python_version
import sys

from PIL import Image, __version__ as pillow_version
import pyarrow as pa
import pyarrow.parquet as pq


# Keep the standalone audit command runnable without an editable installation.
if str(Path(__file__).resolve().parents[1] / "src") not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hausavision.release import (
    EXPECTED_ROWS, REVISION, SHARDS, SHARD_SHA256, SOURCE, TEXT_FIELDS,
    decode_image, parquet_schema, verify_shard,
)


SCHEMA = parquet_schema()


def summarize_keys(groups: dict[str, Counter]) -> dict:
    """Summarize overlap with distinct keys and associated rows counted separately."""
    total = sum(groups.values(), Counter())
    split_overlap = {}
    for left, right in combinations(groups, 2):
        shared = groups[left].keys() & groups[right].keys()
        split_overlap[f"{left}/{right}"] = {
            "shared_keys": len(shared),
            f"{left}_rows": sum(groups[left][key] for key in shared),
            f"{right}_rows": sum(groups[right][key] for key in shared),
        }
    shared_with_other_splits = {}
    for split, counts in groups.items():
        shared = [count for key, count in counts.items() if total[key] > count]
        shared_with_other_splits[split] = {"shared_keys": len(shared), "rows": sum(shared)}
    return {
        "unique_all": len(total),
        "unique_per_split": {split: len(counts) for split, counts in groups.items()},
        "repeated_keys_all": sum(count > 1 for count in total.values()),
        "keys_by_row_frequency": dict(sorted(Counter(total.values()).items())),
        "overlap": split_overlap,
        "shared_with_other_splits": shared_with_other_splits,
    }


def audit_release(directory: Path) -> dict:
    identities = {
        kind: {split: Counter() for split in SHARDS}
        for kind in ("qa_id", "image_bytes", "image_rgb", "image_path", "qa_en", "qa_ha", "image_bilingual_qa")
    }
    report = {
        "hub_revision": REVISION,
        "versions": {"python": python_version(), "pillow": pillow_version, "pyarrow": pa.__version__},
        "shards": {},
        "splits": {},
    }
    for split, filenames in SHARDS.items():
        issues = Counter()
        formats = Counter()
        dimensions = Counter()
        row_count = 0
        for filename in filenames:
            path = directory / filename
            checksum = verify_shard(path, SHARD_SHA256[filename])
            report["shards"][filename] = {"url": f"{SOURCE}/{filename}", "sha256": checksum}
            with pq.ParquetFile(path) as parquet:
                fields = {field.name: field.type for field in parquet.schema_arrow}
                if fields != SCHEMA:
                    raise ValueError(f"Unexpected schema in {filename}: {fields}")
                for batch in parquet.iter_batches(batch_size=32):
                    for row in batch.to_pylist():
                        row_count += 1
                        qa_id = row["qa_id"]
                        if qa_id is None:
                            issues["null_qa_id"] += 1
                        else:
                            identities["qa_id"][split][qa_id] += 1
                        for field in TEXT_FIELDS:
                            value = row[field]
                            if value is None:
                                issues[f"null_{field}"] += 1
                            elif not value.strip():
                                issues[f"blank_{field}"] += 1
                        for language in ("en", "ha"):
                            pair = (row[f"ques_{language}"], row[f"ans_{language}"])
                            if all(value and value.strip() for value in pair):
                                identities[f"qa_{language}"][split][pair] += 1
                        source = row["image"] or {}
                        if source.get("path"):
                            identities["image_path"][split][source["path"]] += 1
                        else:
                            issues["missing_image_path"] += 1
                        data = source.get("bytes")
                        if not data:
                            issues["missing_image_bytes"] += 1
                            continue
                        identities["image_bytes"][split][sha256(data).hexdigest()] += 1
                        try:
                            rgb, image_format, (width, height) = decode_image(data)
                        except (OSError, ValueError, Image.DecompressionBombError):
                            issues["undecodable_image"] += 1
                            continue
                        identities["image_rgb"][split][rgb] += 1
                        bilingual = tuple(row[field] for field in TEXT_FIELDS)
                        if all(value and value.strip() for value in bilingual):
                            identities["image_bilingual_qa"][split][(rgb, *bilingual)] += 1
                        formats[image_format or "unknown"] += 1
                        dimensions[f"{width}x{height}"] += 1
        if row_count != EXPECTED_ROWS[split]:
            raise ValueError(f"Unexpected {split} row count {row_count}; expected {EXPECTED_ROWS[split]}")
        report["splits"][split] = {
            "rows": row_count,
            "issues": dict(issues),
            "image_formats": dict(formats),
            "image_dimensions": dict(dimensions),
        }
    report["identity_counts"] = {kind: summarize_keys(groups) for kind, groups in identities.items()}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the four pinned Parquet shards")
    args = parser.parse_args()
    print(json.dumps(audit_release(args.directory), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
