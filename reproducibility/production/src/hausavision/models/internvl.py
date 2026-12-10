"""Adapter for OpenGVLab's exact custom-code InternVL3.5 Instruct checkpoint."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PIL import Image

from .base import InferenceInput, InferenceOutput, ModelAdapter, completion_span, generation_settings

IMAGE_SIZE = 448
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
THINKING_SYSTEM_PROMPT = """You are an AI assistant that rigorously follows this response protocol:
1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.
2. After the thinking section, provide a clear, concise, and direct answer to the user's question. Separate the answer from the think section with a newline.
Ensure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section."""


def tile_image(image: Image.Image, max_tiles: int = 12) -> list[Image.Image]:
    """Apply the model card's aspect-ratio tiling, including its optional thumbnail."""
    image = image.convert("RGB")
    width, height = image.size
    ratio = width / height
    grids = {
        (columns, rows)
        for columns in range(1, max_tiles + 1)
        for rows in range(1, max_tiles + 1)
        if columns * rows <= max_tiles
    }
    best_error = float("inf")
    columns, rows = 1, 1
    for grid_columns, grid_rows in sorted(grids, key=lambda grid: grid[0] * grid[1]):
        error = abs(ratio - grid_columns / grid_rows)
        if error < best_error or (
            error == best_error and width * height > 0.5 * IMAGE_SIZE**2 * grid_columns * grid_rows
        ):
            best_error = error
            columns, rows = grid_columns, grid_rows
    resized = image.resize((IMAGE_SIZE * columns, IMAGE_SIZE * rows), resample=Image.Resampling.BICUBIC)
    tiles = [
        resized.crop((x * IMAGE_SIZE, y * IMAGE_SIZE, (x + 1) * IMAGE_SIZE, (y + 1) * IMAGE_SIZE))
        for y in range(rows)
        for x in range(columns)
    ]
    if len(tiles) > 1:
        tiles.append(image.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BICUBIC))
    return tiles


class _ChatTokenizer:
    """Capture native chat's continuation IDs while delegating its tokenizer calls."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.generated_ids: list[int] | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.tokenizer(*args, **kwargs)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.tokenizer.convert_tokens_to_ids(token)

    def batch_decode(self, token_ids: Any, **kwargs: Any) -> list[str]:
        self.generated_ids = token_ids[0].tolist()
        return self.tokenizer.batch_decode(token_ids, **kwargs)


class InternVLAdapter(ModelAdapter):
    model_key = "internvl"
    _default_system_message: str

    def _load_checkpoint(self, transformers: Any, quantization_args: dict[str, Any]) -> tuple[Any, Any]:
        remote_args = {**self._checkpoint_args(), "code_revision": self.spec.revision, "trust_remote_code": True}
        dtype_arg = "torch_dtype" if transformers.__version__.startswith("4.") else "dtype"
        tokenizer = transformers.AutoTokenizer.from_pretrained(self.spec.checkpoint, use_fast=False, **remote_args)
        model = transformers.AutoModel.from_pretrained(
            self.spec.checkpoint,
            **remote_args,
            **{dtype_arg: self.dtype},
            device_map=self._device_map(),
            use_flash_attn=False,
            **quantization_args,
        ).eval()
        self._default_system_message = model.system_message
        return model, tokenizer

    def _pixels(self, image: Image.Image, max_tiles: int) -> Any:
        from torchvision.transforms import Compose, Normalize, ToTensor

        transform = Compose([ToTensor(), Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        return self._torch.stack([transform(tile) for tile in tile_image(image, max_tiles)]).to(
            device=self.device, dtype=self.dtype,
        )

    def _generate(self, items: Sequence[InferenceInput], options: dict[str, Any]) -> list[InferenceOutput]:
        max_tiles = options.pop("max_tiles", 12)
        if isinstance(max_tiles, bool) or not isinstance(max_tiles, int) or not 1 <= max_tiles <= 12:
            raise ValueError("InternVL max_tiles must be an integer from 1 through 12")
        settings, thinking = generation_settings(options)
        results = []
        self._model.system_message = THINKING_SYSTEM_PROMPT if thinking else self._default_system_message
        try:
            for item in items:
                if "<image>" in item.prompt:
                    raise ValueError("InternVL inserts its native <image> placeholder. Supply the image separately")
                pixels = None if item.image is None else self._pixels(item.image, max_tiles)
                tokenizer = _ChatTokenizer(self._processor)
                run_settings = settings.copy()
                response = self._model.chat(tokenizer, pixels, item.prompt, run_settings, history=None)
                if not isinstance(response, str) or tokenizer.generated_ids is None:
                    raise RuntimeError("InternVL chat did not return text and continuation tokens")
                count, finish = completion_span(
                    tokenizer.generated_ids, run_settings.get("eos_token_id"), settings["max_new_tokens"],
                )
                raw = self._processor.decode(
                    tokenizer.generated_ids[:count], skip_special_tokens=False, clean_up_tokenization_spaces=False,
                )
                results.append(self._answer_output(raw, count, finish, thinking=thinking))
        finally:
            self._model.system_message = self._default_system_message
        return results
