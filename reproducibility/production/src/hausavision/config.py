"""Versioned configuration and deterministic experiment provenance."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import tomllib
from typing import Any

CONDITIONS = (
    "english_image",
    "hausa_image",
    "hausa_text_only",
    "hausa_mismatched_image",
    "hausa_variant",
    "translation_pivot",
    "hausa_question_english_answer",
    "english_question_hausa_answer",
)
MODEL_KEYS = frozenset({"qwen", "gemma", "internvl"})
GENERATION_KEYS = {"max_new_tokens", "do_sample", "temperature", "top_p", "top_k", "thinking"}
MODEL_VISUAL_OPTION = {"qwen": "max_pixels", "gemma": "max_soft_tokens", "internvl": "max_tiles"}
RUNTIME_OPTIONS = {
    "device": {"auto", "cpu", "cuda", "mps"},
    "dtype": {"auto", "float32", "float16", "bfloat16"},
    "quantization": {None, "4bit", "8bit"},
}
SEMANTIC_REVIEW_DESIGNS = ("descriptive", "full_census", "probability_sample")


def _valid_runtime_value(key: str, value: Any) -> bool:
    if value is None:
        return key == "quantization"
    return isinstance(value, str) and (value in RUNTIME_OPTIONS[key] or key == "device" and re.fullmatch(r"cuda:[0-9]+", value) is not None)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def object_digest(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as file:
        from hashlib import file_digest as digest_file

        return digest_file(file, "sha256").hexdigest()


@dataclass(frozen=True)
class RunConfig:
    path: Path
    values: dict

    def file(self, name: str) -> Path | None:
        value = self.values.get(name)
        return self.path.parent / value if value is not None else None

    @property
    def mode(self) -> str:
        return self.values["mode"]

    def runtime_for(self, model: str) -> dict:
        keys = {*RUNTIME_OPTIONS, "batch_size"}
        return {key: self.values.get(key) for key in keys} | self.values.get("model_runtime", {}).get(model, {})

    def generation_for(self, model: str) -> dict:
        return self.values["generation"] | self.values.get("model_generation", {}).get(model, {})


def read_config(path: str | Path) -> RunConfig:
    path = Path(path).resolve()
    with path.open("rb") as file:
        raw = tomllib.load(file)
    defaults = {
        "schema_version": 1,
        "mode": "development",
        "dataset_mode": "image_disjoint",
        "split": "validation",
        "models": ["qwen", "gemma", "internvl"],
        "conditions": ["english_image", "hausa_image"],
        "seed": 42,
        "batch_size": 1,
        "device": "auto",
        "dtype": "auto",
        "generation": {},
    }
    optional = {"manifest", "variants", "translation", "limit", "quantization", "variant_types", "variant_review", "model_runtime", "model_generation"}
    extra = raw.keys() - defaults.keys() - optional
    if extra:
        raise ValueError(f"Unknown experiment options {sorted(extra)}")
    values = defaults | raw
    if type(values["schema_version"]) is not int or values["schema_version"] != 1:
        raise ValueError("Expected experiment schema version 1")
    for key in ("manifest", "variants", "translation"):
        if key in values and (not isinstance(values[key], str) or not values[key].strip()):
            raise ValueError(f"{key} must be a nonempty path")
    if "manifest" not in values:
        raise ValueError("Set manifest in the experiment configuration")
    if values["mode"] not in ("development", "exploratory", "confirmatory"):
        raise ValueError("Unknown run mode")
    if values["dataset_mode"] not in ("official", "image_disjoint"):
        raise ValueError("Unknown dataset mode")
    if values["split"] not in ("train", "validation", "test"):
        raise ValueError("Unknown dataset split")
    if values["split"] == "test" and values["mode"] == "development":
        raise ValueError("Development runs cannot use the test split")
    if values["mode"] == "development" and values["dataset_mode"] != "image_disjoint":
        raise ValueError("Development runs require an image-disjoint manifest to protect the test split")
    if values["mode"] == "confirmatory" and (
        values["split"] != "test" or values["dataset_mode"] != "image_disjoint" or "limit" in values
    ):
        raise ValueError("Confirmatory runs require the full image-disjoint test cohort")
    for key, allowed in (("models", MODEL_KEYS), ("conditions", CONDITIONS)):
        items = values[key]
        if not isinstance(items, list) or not items or not all(isinstance(item, str) and item in allowed for item in items):
            raise ValueError(f"{key} must contain entries from {sorted(allowed)}")
        if len(set(items)) != len(items):
            raise ValueError(f"Duplicate {key} entries")
    if "variant_review" in values and (values["variant_review"] != "two_author_exploratory"
            or values["mode"] != "confirmatory" or "hausa_variant" not in values["conditions"]):
        raise ValueError("The two-author variant review is restricted to an explicitly approved held-out variant plan")
    if "variant_types" in values:
        from .annotations import VARIANT_TYPES

        types = values["variant_types"]
        if (not isinstance(types, list) or not types or not all(isinstance(value, str) and value in VARIANT_TYPES for value in types)
                or len(set(types)) != len(types)):
            raise ValueError(f"variant_types must contain unique entries from {VARIANT_TYPES}")
    for key in ("seed", "batch_size", "limit"):
        if key in values and (type(values[key]) is not int or values[key] < (0 if key == "seed" else 1)):
            raise ValueError(f"Invalid {key}")
    if not 0 <= values["seed"] < 2**32:
        raise ValueError("seed must be between 0 and 2**32 - 1")
    for key in RUNTIME_OPTIONS:
        if not _valid_runtime_value(key, values.get(key)):
            raise ValueError(f"Invalid {key}")
    for field in ("model_runtime", "model_generation"):
        overrides = values.get(field, {})
        if not isinstance(overrides, dict) or overrides.keys() - set(values["models"]):
            raise ValueError(f"{field} must map configured model keys to option tables")
        for model, options in overrides.items():
            if not isinstance(options, dict):
                raise ValueError(f"{field}.{model} must be an option table")
            if field == "model_runtime":
                if options.keys() - {*RUNTIME_OPTIONS, "batch_size"}:
                    raise ValueError(f"Unknown {field}.{model} options")
                if any(key in options and not _valid_runtime_value(key, options[key]) for key in RUNTIME_OPTIONS):
                    raise ValueError(f"Invalid {field}.{model} option")
                size = options.get("batch_size", values["batch_size"])
                if type(size) is not int or size < 1:
                    raise ValueError(f"Invalid {field}.{model} batch size")
            else:
                visual = MODEL_VISUAL_OPTION[model]
                if options.keys() - {visual} or any(type(value) is not int or value < 1 for value in options.values()):
                    raise ValueError(f"{field}.{model} permits the positive integer {visual}")
    generation = values["generation"]
    if not isinstance(generation, dict) or generation.keys() - GENERATION_KEYS:
        raise ValueError(f"Generation options must be chosen from {sorted(GENERATION_KEYS)}")
    generation = {"max_new_tokens": 48, "do_sample": False, "thinking": False} | generation
    if type(generation["max_new_tokens"]) is not int or generation["max_new_tokens"] < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if any(type(generation[key]) is not bool for key in ("do_sample", "thinking")):
        raise ValueError("do_sample and thinking must be boolean")
    if not generation["do_sample"] and generation.keys() & {"temperature", "top_p", "top_k"}:
        raise ValueError("Sampling parameters require do_sample=true")
    config = RunConfig(path, values)
    if generation["do_sample"] and any(config.runtime_for(model)["batch_size"] != 1 for model in values["models"]):
        raise ValueError("Sampled runs use batch size one to preserve per-item seeds on resumption")
    if "temperature" in generation and (type(generation["temperature"]) not in (float, int) or generation["temperature"] <= 0):
        raise ValueError("temperature must be positive")
    if "top_p" in generation and (type(generation["top_p"]) not in (float, int) or not 0 < generation["top_p"] <= 1):
        raise ValueError("top_p must be in (0, 1]")
    if "top_k" in generation and (type(generation["top_k"]) is not int or generation["top_k"] < 1):
        raise ValueError("top_k must be a positive integer")
    canonical_json(generation)
    values["generation"] = generation
    return config


def read_analysis_plan(path: Path) -> dict:
    with path.open("rb") as file:
        plan = tomllib.load(file)
    fields = {"schema_version", "replicates", "seed", "min_clusters", "run_test"}
    if not fields <= plan.keys() or plan.keys() - fields - {"semantic_margin", "semantic_review"}:
        raise ValueError("Analysis plan has missing or unknown fields")
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1:
        raise ValueError("Expected analysis plan schema version 1")
    for key, lower in (("replicates", 200), ("seed", 0), ("min_clusters", 2)):
        if type(plan[key]) is not int or plan[key] < lower:
            raise ValueError(f"Invalid analysis plan {key}")
    if type(plan["run_test"]) is not bool:
        raise ValueError("run_test must be boolean")
    if "semantic_margin" in plan and (type(plan["semantic_margin"]) not in (float, int) or not 0 < plan["semantic_margin"] < 1):
        raise ValueError("semantic_margin must be a proportion strictly between zero and one")
    if plan.get("semantic_review", "descriptive") not in SEMANTIC_REVIEW_DESIGNS:
        raise ValueError(f"semantic_review must be one of {SEMANTIC_REVIEW_DESIGNS}")
    if plan["run_test"] and "semantic_margin" in plan and plan.get("semantic_review") != "full_census":
        raise ValueError("An RQ3 margin test requires the full_census review design")
    return plan
