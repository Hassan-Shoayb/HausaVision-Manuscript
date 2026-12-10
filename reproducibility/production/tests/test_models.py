"""Unit tests for the model integrations without model weights or accelerator access."""

from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from hausavision.models import EXTRACTION_VERSION, InferenceInput, SPECS, create_adapter, extract_answer
from hausavision.models.hardware import resolve_device, resolve_dtype
from hausavision.models.internvl import THINKING_SYSTEM_PROMPT, tile_image


class FakeBatch(dict):
    def to(self, **kwargs):
        self.device_args = kwargs
        return self


class ModelAdapterTests(unittest.TestCase):
    def fake_runtime(self, adapter, model, processor):
        adapter._torch = SimpleNamespace(inference_mode=nullcontext)
        adapter._model = model
        adapter._processor = processor
        adapter.device = "cpu"
        adapter.dtype = "float32"

    def fake_native(self, key, decoded):
        processor = Mock()
        processor.apply_chat_template.side_effect = lambda conversations, **kwargs: FakeBatch(
            input_ids=np.array([[0, 2, 3]] * len(conversations)),
        )
        processor.decode.side_effect = lambda ids, skip_special_tokens, **kwargs: decoded[tuple(ids)][
            int(skip_special_tokens)
        ]
        model = Mock()
        model.generation_config.eos_token_id = [99, 98]
        adapter = create_adapter(key, device="cpu")
        self.fake_runtime(adapter, model, processor)
        return adapter, model, processor

    def test_qwen_batches_in_image_order_and_slices_prompt_and_padding(self):
        adapter, model, processor = self.fake_native("qwen", {
            (8, 99): ("Biyu<|im_end|>", "Biyu"),
            (11, 12, 14): ("Three bags", "Three bags"),
            (9, 98): ("Blue<|endoftext|>", "Blue"),
        })
        model.generate.side_effect = [
            np.array([[0, 2, 3, 8, 99, 0], [0, 2, 3, 11, 12, 14]]),
            np.array([[0, 2, 3, 9, 98, 0]]),
        ]
        image = Image.new("RGB", (4, 4))
        outputs = adapter.generate(
            [InferenceInput("Nawa?", image), InferenceInput("How many?", image), InferenceInput("Color?")],
            max_new_tokens=3, max_pixels=200_000,
        )
        self.assertEqual([item.answer for item in outputs], ["Biyu", "Three bags", "Blue"])
        self.assertEqual([item.generated_tokens for item in outputs], [2, 3, 2])
        self.assertEqual([item.finish_reason for item in outputs], ["stop", "length", "stop"])
        for item in outputs:
            self.assertEqual(extract_answer(item.raw_output, json.loads(json.dumps(item.extraction))), item.answer)
        first, second = processor.apply_chat_template.call_args_list
        self.assertEqual(first.args[0][0][0]["content"][0], {"type": "image", "image": image})
        self.assertEqual(second.args[0][0][0]["content"], [{"type": "text", "text": "Color?"}])
        self.assertEqual(first.kwargs["processor_kwargs"]["images_kwargs"]["size"]["longest_edge"], 200_000)
        self.assertNotIn("images_kwargs", second.kwargs["processor_kwargs"])
        self.assertFalse(first.kwargs["enable_thinking"])
        self.assertFalse(model.generate.call_args_list[0].kwargs["do_sample"])

    def test_qwen_thinking_never_promotes_incomplete_reasoning(self):
        adapter, model, processor = self.fake_native("qwen", {(8,): ("partial", "partial")})
        model.generate.return_value = np.array([[0, 2, 3, 8]])
        output = adapter.generate([InferenceInput("Nawa?")], max_new_tokens=1, thinking=True)[0]
        self.assertEqual((output.raw_output, output.answer, output.finish_reason), ("partial", "", "length"))
        self.assertTrue(processor.apply_chat_template.call_args.kwargs["enable_thinking"])

    def test_gemma_replays_pinned_response_delimiters_without_processor(self):
        raw = "<|channel>thought\ntext<channel|> biyu<turn|>"
        adapter, model, processor = self.fake_native("gemma", {(8, 99): (raw, "unparsed")})
        pixels = Mock(numel=Mock(return_value=128))
        positions = Mock(numel=Mock(return_value=16))
        processor.apply_chat_template.side_effect = None
        processor.apply_chat_template.return_value = FakeBatch(
            input_ids=np.array([[0, 2, 3]]), pixel_values=pixels, image_position_ids=positions,
        )
        model.generate.return_value = np.array([[0, 2, 3, 8, 99]])
        image = Image.new("RGB", (8, 6))
        output = adapter.generate([InferenceInput("Nawa?", image)], max_soft_tokens=140)[0]
        self.assertEqual((output.raw_output, output.answer), (raw, "biyu"))
        self.assertEqual(extract_answer(raw, output.extraction), "biyu")
        processor.parse_response.assert_not_called()
        self.assertEqual(processor.apply_chat_template.call_args.args[0][0][0]["content"], [
            {"type": "image", "image": image}, {"type": "text", "text": "Nawa?"},
        ])
        self.assertIs(model.generate.call_args.kwargs["pixel_values"], pixels)
        self.assertIs(model.generate.call_args.kwargs["image_position_ids"], positions)
        self.assertEqual(
            processor.apply_chat_template.call_args.kwargs["processor_kwargs"]["images_kwargs"],
            {"max_soft_tokens": 140},
        )

    def test_gemma_image_request_requires_nonempty_vision_inputs(self):
        adapter, model, processor = self.fake_native("gemma", {})
        processor.apply_chat_template.side_effect = None
        pixels = Mock(numel=Mock(return_value=128))
        empty = Mock(numel=Mock(return_value=0))
        image = Image.new("RGB", (8, 6))
        for vision_inputs, missing in (
            ({}, "pixel_values"),
            ({"pixel_values": empty}, "pixel_values"),
            ({"pixel_values": pixels, "image_position_ids": empty}, "image_position_ids"),
        ):
            with self.subTest(missing=missing, vision_inputs=vision_inputs):
                processor.apply_chat_template.return_value = FakeBatch(input_ids=np.array([[0, 2, 3]]), **vision_inputs)
                with self.assertRaisesRegex(ValueError, f"Gemma image prompt produced no {missing}"):
                    adapter.generate([InferenceInput("Nawa?", image)])
        model.generate.assert_not_called()

    def test_gemma_does_not_score_a_truncated_thought_as_an_answer(self):
        raw = "<|channel>thought\nNo final answer yet"
        adapter, model, processor = self.fake_native("gemma", {(8,): (raw, "No final answer yet")})
        model.generate.return_value = np.array([[0, 2, 3, 8]])
        output = adapter.generate([InferenceInput("Nawa?")], thinking=True, max_new_tokens=1)[0]
        self.assertEqual((output.raw_output, output.answer, output.finish_reason), (raw, "", "length"))
        processor.parse_response.assert_not_called()

    def test_internvl_uses_native_chat_for_image_and_text_and_captures_continuation(self):
        adapter = create_adapter("internvl", device="cpu")
        model = Mock()
        tokenizer = Mock()
        tokenizer.batch_decode.return_value = ["<think>logic</think> Uku"]
        tokenizer.decode.return_value = "<think>logic</think> Uku<|im_end|>"
        adapter._default_system_message = "native"
        adapter._pixels = Mock(return_value="image tensor")
        self.fake_runtime(adapter, model, tokenizer)
        statuses = []

        def native_chat(proxy, pixels, prompt, generation, history=None):
            statuses.append((pixels, prompt, model.system_message, "eos_token_id" in generation, history))
            generation["eos_token_id"] = 99
            return proxy.batch_decode(np.array([[5, 8, 99]]), skip_special_tokens=True)[0]

        model.chat.side_effect = native_chat
        image = Image.new("RGB", (8, 6))
        outputs = adapter.generate([InferenceInput("Nawa?", image), InferenceInput("Nawa?")], thinking=True, max_tiles=3)
        self.assertEqual(statuses, [
            ("image tensor", "Nawa?", THINKING_SYSTEM_PROMPT, False, None),
            (None, "Nawa?", THINKING_SYSTEM_PROMPT, False, None),
        ])
        adapter._pixels.assert_called_once_with(image, 3)
        for output in outputs:
            self.assertEqual((output.raw_output, output.answer), ("<think>logic</think> Uku<|im_end|>", "Uku"))
            self.assertEqual((output.generated_tokens, output.finish_reason), (3, "stop"))
            self.assertEqual(extract_answer(output.raw_output, output.extraction), "Uku")
        self.assertEqual(model.system_message, "native")

    def test_extraction_metadata_and_unfinished_protocol_are_deterministic(self):
        examples = [
            ("qwen", False, "<think>gajere", ""),
            ("qwen", True, "reasoning</think> Ƙwai<|im_end|>", "Ƙwai"),
            ("gemma", False, "Ƙwai<turn|>later", "Ƙwai"),
            ("gemma", True, "<|channel>thought\nunfinished<turn|>", ""),
            ("gemma", True, "<|channel>thought\nunfinished<eos><channel|>after stop", ""),
            ("gemma", False, "<|channel>unexpected\nunknown", ""),
            ("internvl", False, "<img><IMG_CONTEXT></img> Ɗaya.<|im_end|>", "Ɗaya."),
            ("internvl", True, "reasoning without a boundary", ""),
        ]
        for key, thinking, raw, expected in examples:
            with self.subTest(key=key, raw=raw):
                replay = {"version": EXTRACTION_VERSION, "model": key, "thinking": thinking}
                self.assertEqual(extract_answer(raw, replay), expected)
        with self.assertRaisesRegex(ValueError, "metadata"):
            extract_answer("Biyu", {"version": EXTRACTION_VERSION, "model": "qwen", "thinking": 1})

    def test_tiling_preserves_aspect_and_adds_thumbnail_only_for_multiple_tiles(self):
        image = Image.new("RGBA", (1200, 400), "white")
        image.paste("red", (0, 0, 400, 400))
        tiles = tile_image(image, 3)
        self.assertEqual(len(tiles), 4)
        self.assertTrue(all(tile.size == (448, 448) and tile.mode == "RGB" for tile in tiles))
        self.assertEqual(tiles[0].getpixel((224, 224)), (255, 0, 0))
        self.assertEqual(tiles[1].getpixel((224, 224)), (255, 255, 255))
        self.assertEqual(len(tile_image(image, 1)), 1)

    def test_hardware_guards_dtype_and_quantization_instead_of_falling_back(self):
        fake_torch = SimpleNamespace(
            float32="float32", float16="float16", bfloat16="bfloat16",
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        )
        self.assertEqual(resolve_device(fake_torch, "auto"), "cpu")
        self.assertEqual(resolve_dtype(fake_torch, "cpu", "auto"), "float32")
        with self.assertRaisesRegex(ValueError, "CUDA was requested"):
            resolve_device(fake_torch, "cuda")
        with self.assertRaisesRegex(ValueError, "CPU float16"):
            resolve_dtype(fake_torch, "cpu", "fp16")

        fake_transformers = SimpleNamespace(__version__="5.13.0")
        with patch.dict(sys.modules, torch=fake_torch, transformers=fake_transformers):
            adapter = create_adapter("gemma", device="cpu", quantization="4bit")
            with self.assertRaisesRegex(ValueError, "require CUDA"):
                adapter.load()
            self.assertIsNone(adapter.device)

    def test_model_loaders_pin_weights_and_internvl_code(self):
        processor = Mock()
        model = Mock()
        model.eval.return_value = model
        fake_transformers = SimpleNamespace(
            __version__="5.13.0",
            AutoProcessor=Mock(from_pretrained=Mock(return_value=processor)),
            AutoModelForMultimodalLM=Mock(from_pretrained=Mock(return_value=model)),
            AutoTokenizer=Mock(from_pretrained=Mock(return_value=processor)),
            AutoModel=Mock(from_pretrained=Mock(return_value=model)),
        )
        for key in SPECS:
            with self.subTest(key=key):
                adapter = create_adapter(key, device="cpu")
                args = {}
                adapter.device = "cpu"
                adapter.dtype = "float32"
                adapter._load_checkpoint(fake_transformers, args)
                loader = fake_transformers.AutoModel if key == "internvl" else fake_transformers.AutoModelForMultimodalLM
                call = loader.from_pretrained.call_args
                self.assertEqual(call.args, (SPECS[key].checkpoint,))
                self.assertEqual(call.kwargs["revision"], SPECS[key].revision)
                self.assertEqual(call.kwargs["device_map"], {"": "cpu"})
                if key == "internvl":
                    self.assertTrue(call.kwargs["trust_remote_code"])
                    self.assertEqual(call.kwargs["code_revision"], SPECS[key].revision)
                    self.assertFalse(call.kwargs["use_flash_attn"])
                else:
                    self.assertNotIn("trust_remote_code", call.kwargs)
                    self.assertEqual(processor.tokenizer.padding_side, "left")

    def test_bnb_precision_options_stay_explicit(self):
        config = Mock()
        fake_transformers = SimpleNamespace(BitsAndBytesConfig=config)
        capability = Mock(return_value=(8, 0))
        torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=capability))
        adapter = create_adapter("qwen", device="cuda", dtype="bfloat16", quantization="4bit")
        adapter.device, adapter.dtype, adapter._torch = "cuda:0", "bfloat16", torch
        self.assertIs(adapter._quantization_config(fake_transformers), config.return_value)
        config.assert_called_once_with(
            load_in_4bit=True, load_in_8bit=False,
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype="bfloat16",
        )
        capability.return_value = (7, 0)
        adapter = create_adapter("internvl", device="cuda", quantization="8bit")
        adapter.device, adapter._torch = "cuda:0", torch
        with self.assertRaisesRegex(ValueError, "Turing"):
            adapter._quantization_config(fake_transformers)

    def test_mps_stages_source_weights_on_cpu_before_accelerator_transfer(self):
        model, processor = Mock(), Mock()
        model.eval.return_value = model
        model_loader = Mock(from_pretrained=Mock(return_value=model))
        fake_transformers = SimpleNamespace(
            __version__="4.52.1", AutoModel=model_loader,
            AutoTokenizer=Mock(from_pretrained=Mock(return_value=processor)),
        )
        fake_torch = SimpleNamespace(
            float16="float16",
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            mps=Mock(),
        )
        with patch.dict(sys.modules, torch=fake_torch, transformers=fake_transformers):
            adapter = create_adapter("internvl", device="mps")
            adapter.load()
            try:
                self.assertEqual(model_loader.from_pretrained.call_args.kwargs["device_map"], {"": "cpu"})
                self.assertEqual(model_loader.from_pretrained.call_args.kwargs["torch_dtype"], "float16")
                model.to.assert_called_once_with("mps")
            finally:
                adapter.close()


if __name__ == "__main__":
    unittest.main()
