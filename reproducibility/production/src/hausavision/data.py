"""Prepare verified HaVQA manifests and image-disjoint candidate splits."""

from collections import Counter
from collections.abc import Iterable, Iterator
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

from PIL import Image

from .release import (
    EXPECTED_ROWS, REVISION, SHARDS, SHARD_SHA256, SOURCE, TEXT_FIELDS,
    decode_image, file_sha256, image_identity, open_release_image, parquet_schema, verify_shard,
)


MANIFEST_VERSION = 1
SPLIT_PRIORITY = {"train": 0, "validation": 1, "test": 2}
FILENAMES = {
    "official": "official.jsonl",
    "candidate": "candidate_image_disjoint.jsonl",
    "excluded": "excluded.jsonl",
    "provenance": "provenance.json",
}
QUESTION_PREFIX = re.compile(r"^\s*(how many|how much|what|which|where|when|who|whose|why|how)\b", re.I)
SHA256_RE = re.compile(r"[0-9a-f]{64}")


def manifest_paths(directory: Path | str) -> dict[str, Path]:
    return {name: Path(directory) / filename for name, filename in FILENAMES.items()}


def download_release(directory: Path | str) -> Path:
    """Download the pinned public shards to a cache, verifying each before publishing it."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, checksum in SHARD_SHA256.items():
        path = directory / filename
        if path.exists():
            verify_shard(path, checksum)
            continue
        with NamedTemporaryFile(dir=directory) as temp:
            try:
                subprocess.run(
                    ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                     "--output", temp.name, f"{SOURCE}/{filename}"],
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                raise OSError(f"could not fetch HaVQA shard {filename} (curl exit {exc.returncode})") from exc
            verify_shard(Path(temp.name), checksum)
            # Link the checked file atomically. A concurrent downloader may finish first.
            try:
                path.hardlink_to(temp.name)
            except FileExistsError:
                verify_shard(path, checksum)
    return directory


def iter_release_rows(directory: Path | str) -> Iterator[tuple[str, dict]]:
    """Yield unchanged Parquet rows and upstream split names in release order."""
    from pyarrow import parquet

    directory = Path(directory)
    expected_schema = parquet_schema()
    for split, filenames in SHARDS.items():
        rows = 0
        for filename in filenames:
            path = directory / filename
            verify_shard(path, SHARD_SHA256[filename])
            with parquet.ParquetFile(path) as shard:
                fields = {field.name: field.type for field in shard.schema_arrow}
                if fields != expected_schema:
                    raise ValueError(f"unexpected HaVQA schema in {filename}: {fields}")
                for batch in shard.iter_batches(batch_size=32):
                    rows += batch.num_rows
                    for row in batch.to_pylist():
                        yield split, row
        if rows != EXPECTED_ROWS[split]:
            raise ValueError(f"expected {EXPECTED_ROWS[split]} rows in {split}, received {rows}")


def question_category(question_en: str) -> str:
    """Return an English question-prefix bucket for descriptive EDA."""
    match = QUESTION_PREFIX.match(question_en)
    return match[1].lower() if match else "other"


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def prepare_release(
    shard_dir: Path | str, output_dir: Path | str, *, exposed_image_ids: Iterable[str] = (),
) -> dict[str, Path]:
    """Publish manifests and original image bytes to a new output directory."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"choose a new manifest directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    exposed = set(exposed_image_ids)
    official: list[dict] = []
    excluded: list[dict] = []
    qa_ids: set[int] = set()
    preferred_split: dict[str, str] = {}
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "release"
        images = staging / "images"
        images.mkdir(parents=True)
        for split, source in iter_release_rows(shard_dir):
            qa_id = source["qa_id"]
            if type(qa_id) is not int or qa_id in qa_ids:
                raise ValueError(f"invalid or duplicate upstream qa_id: {qa_id!r}")
            qa_ids.add(qa_id)
            image = source["image"] or {}
            origin = {"qa_id": qa_id, "source_split": split, "source_image_path": image.get("path")}
            reasons = [f"missing_{field}" for field in TEXT_FIELDS if not (source[field] or "").strip()]
            data = image.get("bytes")
            if not data:
                reasons.append("missing_image_bytes")
            else:
                try:
                    image_id, image_format, (width, height) = decode_image(data)
                except (OSError, ValueError, Image.DecompressionBombError):
                    reasons.append("undecodable_image")
            if reasons:
                excluded.append({**origin, "manifests": ["official", "candidate"], "reasons": reasons})
                continue
            image_sha256 = sha256(data).hexdigest()
            image_path = images / f"{image_sha256}.img"
            if not image_path.exists():
                image_path.write_bytes(data)
            official.append({
                **origin, **{field: source[field] for field in TEXT_FIELDS},
                "manifest_version": MANIFEST_VERSION, "dataset_revision": REVISION,
                "split": split, "image_id": image_id, "image_sha256": image_sha256,
                "image_path": image_path.relative_to(staging).as_posix(),
                "image_format": image_format, "image_width": width, "image_height": height,
                "category": question_category(source["ques_en"]),
            })
            previous = preferred_split.get(image_id, split)
            preferred_split[image_id] = max(previous, split, key=SPLIT_PRIORITY.__getitem__)

        unknown = exposed - preferred_split.keys()
        if unknown:
            raise ValueError(f"exposure list contains unknown image hashes: {sorted(unknown)}")
        candidate: list[dict] = []
        for row in official:
            image_id = row["image_id"]
            reason = None
            if image_id in exposed:
                reason = "prior_development_exposure"
            elif row["source_split"] != preferred_split[image_id]:
                reason = "image_present_in_higher_priority_split"
            if reason:
                excluded.append({
                    "qa_id": row["qa_id"], "source_split": row["source_split"],
                    "source_image_path": row["source_image_path"], "image_id": image_id,
                    "manifests": ["candidate"], "reasons": [reason],
                    "retained_split": None if image_id in exposed else preferred_split[image_id],
                })
            else:
                candidate.append(row)

        paths = manifest_paths(staging)
        _write_jsonl(paths["official"], official)
        _write_jsonl(paths["candidate"], candidate)
        _write_jsonl(paths["excluded"], excluded)
        provenance = {
            "manifest_version": MANIFEST_VERSION,
            "dataset": "HausaNLP/HausaVQA", "dataset_revision": REVISION,
            "shards": {filename: {"url": f"{SOURCE}/{filename}", "sha256": digest}
                       for filename, digest in SHARD_SHA256.items()},
            "official_policy": "retain original memberships for eligible rows",
            "candidate_policy": "retain exact decoded image groups in test, validation, then train priority",
            "image_identity": "SHA-256 of widthxheight: prefix and EXIF-oriented RGB bytes",
            "category_method": "English question prefix heuristic",
            "prior_development_exposure": sorted(exposed),
            "source_split_rows": EXPECTED_ROWS,
            "included_rows": {name: dict(Counter(row["split"] for row in rows))
                              for name, rows in (("official", official), ("candidate", candidate))},
            "excluded_rows": len(excluded),
            "manifest_sha256": {name: file_sha256(paths[name]) for name in ("official", "candidate", "excluded")},
        }
        paths["provenance"].write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    return manifest_paths(output_dir)


def load_manifest(path: Path | str) -> list[dict]:
    """Read a JSONL manifest, requiring unique QA IDs and recognized row fields."""
    path = Path(path)
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected a record in {path}:{number}")
            qa_id = row.get("qa_id")
            fields = (*TEXT_FIELDS, "image_id", "image_sha256", "image_path", "category")
            if (type(qa_id) is not int or qa_id in seen or row.get("manifest_version") != MANIFEST_VERSION
                    or row.get("dataset_revision") != REVISION or row.get("split") not in SPLIT_PRIORITY
                    or row.get("source_split") not in SPLIT_PRIORITY
                    or any(not isinstance(row.get(field), str) or not row[field].strip() for field in fields)
                    or not all(SHA256_RE.fullmatch(row[field]) for field in ("image_id", "image_sha256"))):
                raise ValueError(f"invalid or duplicate manifest row in {path}:{number}")
            seen.add(qa_id)
            rows.append(row)
    return rows


def load_image(row: dict, manifest_path: Path | str) -> Image.Image:
    """Load an upright RGB image and verify its content against its manifest row."""
    root = Path(manifest_path).resolve().parent
    relative = Path(row["image_path"])
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"unsafe relative image path {relative}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError(f"image file SHA-256 mismatch for QA {row['qa_id']}")
    rgb, _ = open_release_image(data)
    if image_identity(rgb) != row["image_id"]:
        rgb.close()
        raise ValueError(f"image pixel SHA-256 mismatch for QA {row['qa_id']}")
    return rgb


def summarize_rows(rows: Iterable[dict]) -> dict:
    """Count lexical lengths, answer strings, heuristic categories, and Hausa letters."""
    fields = {field: Counter() for field in TEXT_FIELDS}
    answers = {language: Counter() for language in ("en", "ha")}
    categories = Counter()
    hausa_letters = Counter(dict.fromkeys("ɓɗƙƴ", 0))
    for row in rows:
        for field, frequencies in fields.items():
            value = row.get(field)
            if isinstance(value, str):
                frequencies[len(value.split())] += 1
        for language, frequencies in answers.items():
            value = row.get(f"ans_{language}")
            if isinstance(value, str):
                frequencies[value] += 1
        if isinstance(row.get("ques_en"), str):
            categories[question_category(row["ques_en"])] += 1
        for field in ("ques_ha", "ans_ha"):
            letters = (row.get(field) or "").lower()
            for character in hausa_letters:
                hausa_letters[character] += letters.count(character)
    return {"lengths": fields, "answer_counts": answers, "categories": categories, "hausa_letters": hausa_letters}
