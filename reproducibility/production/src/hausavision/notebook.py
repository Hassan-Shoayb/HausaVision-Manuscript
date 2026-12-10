"""Shared notebook configuration and development cohort inspection."""

from __future__ import annotations

import os
from pathlib import Path

from .config import RunConfig, read_config


def project_root() -> Path:
    candidate = Path(os.environ.get("HAUSAVISION_ROOT", Path.cwd())).expanduser().resolve()
    for root in (candidate, *candidate.parents):
        if (root / "pyproject.toml").exists() and (root / "configs" / "development.toml").exists():
            return root
    raise FileNotFoundError("Set HAUSAVISION_ROOT to the editable HausaVision checkout")


def prepared_dir(root: Path) -> Path:
    return Path(os.environ.get("HAUSAVISION_PREPARED", os.environ.get("HAVQA_PREPARED_DIR", root / "data/prepared"))).resolve()


def notebook_config(root: Path, *, full: bool = False) -> RunConfig:
    default = root / "configs" / ("confirmatory.toml" if full else "development.toml")
    config = read_config(os.environ.get("HAUSAVISION_CONFIG", default))
    if full and config.mode != "confirmatory":
        raise ValueError("Full mode requires a confirmatory configuration and the matching approval")
    if not full and config.mode == "development" and "HAUSAVISION_CONFIG" not in os.environ:
        manifest = prepared_dir(root) / "candidate_image_disjoint.jsonl"
        return RunConfig(config.path, config.values | {"manifest": str(manifest)})
    return config
