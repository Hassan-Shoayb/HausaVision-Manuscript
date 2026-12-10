"""Pinned HaVQA release files and shared integrity checks."""

from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


REVISION = "6aafa4bc724afbc7a804f5ed50fed370b074ee79"
SOURCE = f"https://huggingface.co/datasets/HausaNLP/HausaVQA/resolve/{REVISION}/data"
SHARDS = {
    "train": ("train-00000-of-00002.parquet", "train-00001-of-00002.parquet"),
    "validation": ("validation-00000-of-00001.parquet",),
    "test": ("test-00000-of-00001.parquet",),
}
EXPECTED_ROWS = {"train": 4816, "validation": 602, "test": 602}
SHARD_SHA256 = {
    "train-00000-of-00002.parquet": "7028cda3e9008450fd29b652ad7e7b7dc83616179716678465296e4955007ccd",
    "train-00001-of-00002.parquet": "b05111e002eb7952ea80a9898e432b29034e3bb9971deefce0edd557a1ea770a",
    "validation-00000-of-00001.parquet": "5053feb4fa342d78174c36931d3c50867082956164843f3509f1063d7465603c",
    "test-00000-of-00001.parquet": "35060e082b0a140f215e32f9da53b71f371ac30d4fa4503d9cdd624155dbc35f",
}
TEXT_FIELDS = ("ques_en", "ans_en", "ques_ha", "ans_ha")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_shard(path: Path, checksum: str) -> str:
    digest = file_sha256(path)
    if digest != checksum:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {digest}")
    return digest


def parquet_schema() -> dict:
    import pyarrow as pa

    return {
        "image": pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
        "qa_id": pa.int32(),
        **dict.fromkeys(TEXT_FIELDS, pa.string()),
    }


def open_release_image(data: bytes) -> tuple[Image.Image, str | None]:
    with Image.open(BytesIO(data)) as image, ImageOps.exif_transpose(image) as oriented:
        return oriented.convert("RGB"), image.format


def image_identity(rgb: Image.Image) -> str:
    width, height = rgb.size
    pixels = sha256(f"{width}x{height}:".encode("ascii"))
    pixels.update(rgb.tobytes())
    return pixels.hexdigest()


def decode_image(data: bytes) -> tuple[str, str | None, tuple[int, int]]:
    """Return the display-oriented RGB identity, format, and dimensions."""
    rgb, image_format = open_release_image(data)
    with rgb:
        return image_identity(rgb), image_format, rgb.size
