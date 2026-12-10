"""Hardware selection and diagnostics without importing model runtimes eagerly."""

from __future__ import annotations

from importlib import metadata
import os
import platform
import re
import sys
from typing import Any


def resolve_device(torch: Any, requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return f"cuda:{torch.cuda.current_device()}"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda" or re.fullmatch(r"cuda:[0-9]+", requested):
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        index = int(requested.split(":")[1]) if ":" in requested else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {index} is out of range")
        return f"cuda:{index}"
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("Apple MPS was requested but is unavailable")
        return requested
    if requested != "cpu":
        raise ValueError(f"Unsupported device {requested!r}. Use auto, cpu, mps or cuda[:index]")
    return requested


def resolve_dtype(torch: Any, device: str, requested: str) -> Any:
    aliases = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
    name = aliases.get(requested, requested)
    cuda = device.startswith("cuda:")
    # Ampere and newer CUDA devices support native BF16 arithmetic.
    cuda_bf16 = cuda and torch.cuda.get_device_capability(device)[0] >= 8
    if name == "auto":
        name = "bfloat16" if cuda_bf16 else "float32" if device == "cpu" else "float16"
    if name not in {"float32", "float16", "bfloat16"}:
        raise ValueError(f"Unsupported dtype {requested!r}. Use auto, float32, float16 or bfloat16")
    if name == "bfloat16" and cuda and not cuda_bf16:
        raise ValueError(f"{device} does not support native BF16")
    if name == "float16" and device == "cpu":
        raise ValueError("CPU float16 model inference is unsupported. Select float32 or bfloat16")
    dtype = getattr(torch, name)
    if device == "mps" and name == "bfloat16":
        try:
            tensor = torch.ones(1, device=device, dtype=dtype)
            (tensor + tensor).cpu()
        except (RuntimeError, TypeError) as exc:
            raise ValueError("The installed macOS/PyTorch MPS stack cannot execute BF16") from exc
    return dtype


def cuda_memory(device: str = "auto", *, reset_peak: bool = False) -> dict[str, int]:
    """Get device and Torch allocator memory in bytes, or an empty mapping on CPU/MPS."""
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available() or device in {"cpu", "mps"}:
        return {}
    resolved = resolve_device(torch, device)
    torch.cuda.synchronize(resolved)
    if reset_peak:
        torch.cuda.reset_peak_memory_stats(resolved)
    free, total = torch.cuda.mem_get_info(resolved)
    return {
        "free_bytes": free,
        "total_bytes": total,
        "allocated_bytes": torch.cuda.memory_allocated(resolved),
        "reserved_bytes": torch.cuda.memory_reserved(resolved),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(resolved),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(resolved),
    }


def inspect_environment() -> dict[str, Any]:
    """Return serializable runtime versions, hardware and available memory."""
    result = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hosted_runtime": (
            "colab" if "COLAB_RELEASE_TAG" in os.environ
            else "kaggle" if "KAGGLE_KERNEL_RUN_TYPE" in os.environ
            else "local"
        ),
        "packages": {},
        "cuda": False,
        "mps": False,
        "mps_fallback_requested": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1",
        "selected_device": None,
        "cuda_devices": [],
    }
    for package in (
        "torch", "torchvision", "transformers", "accelerate", "Pillow", "huggingface_hub",
        "bitsandbytes", "tokenizers", "timm", "einops", "jinja2", "jmespath", "safetensors",
    ):
        try:
            result["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result["packages"][package] = None
    try:
        import torch
    except (ImportError, OSError) as exc:
        result["torch_import_error"] = str(exc)
        return result
    result["cuda"] = torch.cuda.is_available()
    result["cuda_runtime"] = torch.version.cuda
    result["mps"] = torch.backends.mps.is_available()
    result["selected_device"] = resolve_device(torch, "auto")
    if result["mps"]:
        result["mps_memory"] = {
            f"{metric}_bytes": getattr(torch.mps, metric)()
            for metric in ("current_allocated_memory", "driver_allocated_memory", "recommended_max_memory")
            if hasattr(torch.mps, metric)
        }
    if result["cuda"]:
        result["cuda_devices"] = [
            {
                "device": f"cuda:{index}",
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
                **cuda_memory(f"cuda:{index}"),
            }
            for index in range(torch.cuda.device_count())
        ]
    return result
