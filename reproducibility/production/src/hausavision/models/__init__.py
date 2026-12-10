"""Public API for the three pretrained, revision-pinned model adapters."""

from .base import InferenceInput, InferenceOutput, ModelAdapter, ModelSpec
from .extraction import EXTRACTION_VERSION, extract_answer
from .hardware import cuda_memory, inspect_environment
from .huggingface import GemmaAdapter, QwenAdapter
from .internvl import InternVLAdapter

SPECS = {
    "qwen": ModelSpec("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", True, "5.13.0"),
    "gemma": ModelSpec("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37", True, "5.13.0"),
    "internvl": ModelSpec(
        "OpenGVLab/InternVL3_5-4B-Instruct", "a3fd3158be4027880d91ccee80ea8089559e0896", False, "4.52.1",
    ),
}

ADAPTERS = {"qwen": QwenAdapter, "gemma": GemmaAdapter, "internvl": InternVLAdapter}


def create_adapter(
    key: str, device: str = "auto", dtype: str = "auto", quantization: str | None = None,
) -> ModelAdapter:
    """Create an unloaded adapter. Run load() before generate() and close() after completion."""
    if key not in ADAPTERS:
        raise ValueError(f"Unknown model {key!r}. Choose {', '.join(SPECS)}")
    return ADAPTERS[key](SPECS[key], device, dtype, quantization)


__all__ = [
    "EXTRACTION_VERSION", "SPECS", "GemmaAdapter", "InferenceInput", "InferenceOutput", "InternVLAdapter",
    "ModelAdapter", "ModelSpec", "QwenAdapter", "create_adapter", "cuda_memory", "extract_answer", "inspect_environment",
]
