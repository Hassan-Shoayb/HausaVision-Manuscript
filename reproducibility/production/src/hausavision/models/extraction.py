"""Replay the pinned checkpoints' answer-only formats from archived continuations."""

from collections.abc import Mapping
import re

EXTRACTION_VERSION = "native-v1"
_MODELS = frozenset({"qwen", "gemma", "internvl"})

# These markers belong to the pinned templates/tokenizers. Tools and new chat
# turns are outside the single-answer VQA protocol.
_QWEN_STOP = re.compile(r"<\|(?:im_end|endoftext|im_start)\|>|<tool_call>")
_GEMMA_STOP = re.compile(r"<turn\|>|<eos>|<\|(?:tool_response|tool_call|turn)>")
_QWEN_SPECIAL = re.compile(
    r"<\|(?:object_ref_(?:start|end)|box_(?:start|end)|quad_(?:start|end)|"
    r"vision_(?:start|end|pad)|image_pad|video_pad|audio_(?:start|end|pad))\|>"
    r"|<tts_(?:pad|text_bos|text_eod|text_bos_single)>",
)
_INTERNVL_SPECIAL = re.compile(r"</?(?:img|quad|ref|box)>|<IMG_CONTEXT>")


def extract_answer(raw_output: str, extraction: Mapping[str, object]) -> str:
    """Derive the VQA answer from raw generated text and its extraction version."""
    if not isinstance(raw_output, str) or not isinstance(extraction, Mapping):
        raise ValueError("Raw output must be text and extraction metadata must be a mapping")
    if (
        set(extraction) != {"version", "model", "thinking"}
        or extraction["version"] != EXTRACTION_VERSION
        or not isinstance(extraction["model"], str)
        or extraction["model"] not in _MODELS
        or type(extraction["thinking"]) is not bool
    ):
        raise ValueError("Invalid or unsupported answer extraction metadata")

    model = extraction["model"]
    text = raw_output.lstrip()
    if model == "gemma":
        text = _GEMMA_STOP.split(text, maxsplit=1)[0]
        if text.startswith("<|channel>thought\n"):
            _, closed, text = text.partition("<channel|>")
            if not closed:
                return ""
        answer = text.strip()
        return "" if "<|channel>" in answer or "<channel|>" in answer else answer

    text = _QWEN_STOP.split(text, maxsplit=1)[0]
    if extraction["thinking"] or text.startswith("<think>") or "</think>" in text:
        _, closed, text = text.partition("</think>")
        if not closed:
            return ""
    if "<think>" in text or "</think>" in text:
        return ""
    text = _QWEN_SPECIAL.sub("", text)
    if model == "internvl":
        text = _INTERNVL_SPECIAL.sub("", text)
    return text.strip()
