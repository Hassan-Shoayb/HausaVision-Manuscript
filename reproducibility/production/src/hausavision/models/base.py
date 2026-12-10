"""Shared input, output and runtime contracts for pinned VQA checkpoints."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
import gc
from math import isfinite
from typing import Any

from PIL import Image

from .extraction import EXTRACTION_VERSION, extract_answer
from .hardware import resolve_device, resolve_dtype


@dataclass(frozen=True)
class ModelSpec:
    checkpoint: str
    revision: str
    supports_batch: bool
    min_transformers: str


@dataclass(frozen=True)
class InferenceInput:
    prompt: str
    image: Image.Image | None = None


@dataclass(frozen=True)
class InferenceOutput:
    raw_output: str
    answer: str
    generated_tokens: int | None
    finish_reason: str | None
    extraction: dict[str, str | bool] | None = None


class ModelAdapter(ABC):
    """Synchronous, single-device adapter. Loading and generation errors propagate."""

    model_key: str

    def __init__(self, spec: ModelSpec, device: str, dtype: str, quantization: str | None) -> None:
        self.spec = spec
        self.requested_device = device
        self.requested_dtype = dtype
        formats = {None: None, "4bit": "bnb-4bit", "8bit": "bnb-8bit", "bnb-4bit": "bnb-4bit", "bnb-8bit": "bnb-8bit"}
        if quantization not in formats:
            raise ValueError("Quantization must be None, bnb-4bit or bnb-8bit")
        self.quantization = formats[quantization]
        self.device: str | None = None
        self.dtype: Any = None
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None

    def load(self) -> None:
        """Load the pinned checkpoint onto a single device without automatic offload."""
        if self._model is not None:
            return
        try:
            import torch
            import transformers
            from packaging.version import Version
        except ImportError as exc:
            raise RuntimeError("Install the checkpoint-specific requirements before loading a model") from exc
        if Version(transformers.__version__) < Version(self.spec.min_transformers):
            raise RuntimeError(
                f"{self.spec.checkpoint} requires Transformers >= {self.spec.min_transformers}; "
                f"found {transformers.__version__}"
            )
        self._torch = torch
        try:
            self.device = resolve_device(torch, self.requested_device)
            self.dtype = resolve_dtype(torch, self.device, self.requested_dtype)
            quantization_args: dict[str, Any] = {}
            if self.quantization is not None:
                quantization_args["quantization_config"] = self._quantization_config(transformers)
            self._model, self._processor = self._load_checkpoint(transformers, quantization_args)
            if self.device == "mps":
                self._model.to("mps")
        except BaseException:
            with suppress(RuntimeError):
                self.close()
            raise

    def _quantization_config(self, transformers: Any) -> Any:
        assert self.device is not None
        if not self.device.startswith("cuda:"):
            raise ValueError("HausaVision's bitsandbytes configurations require CUDA")
        capability = self._torch.cuda.get_device_capability(self.device)
        if self.quantization == "bnb-8bit" and capability < (7, 5):
            raise ValueError("bitsandbytes 8-bit requires a CUDA GPU of Turing generation or newer")
        if capability < (6, 0):
            raise ValueError("bitsandbytes 4-bit requires a CUDA GPU of Pascal generation or newer")
        return transformers.BitsAndBytesConfig(
            load_in_4bit=self.quantization == "bnb-4bit",
            load_in_8bit=self.quantization == "bnb-8bit",
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=self.dtype,
        )

    def _checkpoint_args(self) -> dict[str, str]:
        return {"revision": self.spec.revision}

    def _device_map(self) -> dict[str, str | None]:
        # Convert BF16 source weights on CPU before moving them to an MPS device.
        return {"": "cpu" if self.device == "mps" else self.device}

    @abstractmethod
    def _load_checkpoint(self, transformers: Any, quantization_args: dict[str, Any]) -> tuple[Any, Any]:
        raise NotImplementedError

    def close(self) -> None:
        """Release this adapter's model and processor and clean the selected device cache."""
        self._model = None
        self._processor = None
        torch, device = self._torch, self.device
        self._torch = self.device = self.dtype = None
        if torch is None or device is None:
            return
        gc.collect()
        if device.startswith("cuda:"):
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()

    def generate(self, items: Sequence[InferenceInput], **generation: Any) -> list[InferenceOutput]:
        """Return one result per input in the same order. Call load before generation."""
        if not items:
            return []
        if self._model is None:
            raise RuntimeError("Load the model before generating")
        for item in items:
            if not isinstance(item.prompt, str) or not item.prompt.strip():
                raise ValueError("Inference prompts must be nonempty strings")
            if item.image is not None and not isinstance(item.image, Image.Image):
                raise TypeError("Inference images must be PIL images")
        with self._torch.inference_mode():
            outputs = self._generate(items, dict(generation))
        if len(outputs) != len(items):
            raise RuntimeError("The model returned a different number of outputs than inputs")
        return outputs

    def _answer_output(self, raw: str, count: int, finish: str | None, *, thinking: bool) -> InferenceOutput:
        extraction = {"version": EXTRACTION_VERSION, "model": self.model_key, "thinking": thinking}
        return InferenceOutput(raw, extract_answer(raw, extraction), count, finish, extraction)

    @abstractmethod
    def _generate(self, items: Sequence[InferenceInput], options: dict[str, Any]) -> list[InferenceOutput]:
        raise NotImplementedError


def generation_settings(options: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    allowed = {"max_new_tokens", "do_sample", "temperature", "top_p", "top_k", "thinking"}
    if unknown := options.keys() - allowed:
        raise ValueError(f"Unsupported generation settings: {', '.join(sorted(unknown))}")
    settings: dict[str, Any] = {"max_new_tokens": 64, "do_sample": False}
    settings.update((key, value) for key, value in options.items() if key != "thinking")
    thinking = options.get("thinking", False)
    cap = settings["max_new_tokens"]
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if not isinstance(settings["do_sample"], bool) or not isinstance(thinking, bool):
        raise ValueError("do_sample and thinking must be booleans")
    if not settings["do_sample"] and any(key in options for key in ("temperature", "top_p", "top_k")):
        raise ValueError("Sampling parameters require do_sample=True")
    for name in ("temperature", "top_p"):
        if name in options:
            value = options[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            if name == "top_p" and value > 1:
                raise ValueError("top_p must not exceed 1")
    if "top_k" in options:
        value = options["top_k"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("top_k must be a nonnegative integer")
    return settings, thinking


def completion_span(token_ids: list[int], eos: int | Sequence[int] | None, cap: int) -> tuple[int, str | None]:
    """Count emitted tokens including EOS and excluding padding after stopping."""
    stops = {eos} if isinstance(eos, int) else set(eos or ())
    for position, token in enumerate(token_ids, start=1):
        if token in stops:
            return position, "stop"
    return len(token_ids), "length" if len(token_ids) >= cap else None
