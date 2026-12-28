"""Duration policy, actual processor inputs and independent codec budgets."""

import asyncio
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from pydantic import ValidationError

from ov25_harness.codec import Worker, plan
from ov25_harness.codec_worker import MAX_NEW_TOKENS, Model, stop_ids
from ov25_harness.config import Codec, CodecOverrides, Settings
from ov25_harness.video_input import ANSWER_TOKENS


class PlanTests(unittest.TestCase):
    def test_each_inclusive_boundary_and_the_next_frame(self):
        settings = Settings()
        self.assertEqual(settings.chat.encoder_tokens, 11552)
        self.assertIsNone(settings.codec.encoder_tokens)
        for size in ("2b", "4b", "9b"):
            short = (128 if size == "9b" else 64, 313600)
            long = (768, 235200) if size == "9b" else (1024, 156800)
            for seconds, pair in [(30, short), (30.04, (256, 313600)), (120, (256, 313600)),
                                  (120.04, (512, 313600)), (1800, (512, 313600)), (1800.04, long)]:
                with self.subTest(size=size, seconds=seconds):
                    cfg = plan(seconds, size, settings.codec)
                    self.assertEqual((cfg["target_canvas"], cfg["max_pixels"]), pair)
                    self.assertEqual(cfg["num_sampled_frames"], 8 * pair[0])
                    self.assertEqual(cfg["strategy"], "adaptive_pwindow")
                    self.assertEqual(cfg["options"]["pwindow_anchor_policy"], "start")
                    self.assertEqual(cfg["options"]["parallel_segments"], 4 if seconds <= 1800 else 8)
                    self.assertEqual(cfg["options"]["threads_per_segment"], 1)
                    self.assertEqual(cfg["options"]["pwindow_segments"], 0)

    def test_reader_segments_follow_duration_independently_of_canvas_overrides(self):
        short = plan(310.52, "4b", Codec(tc=1024, mp=156800))
        long = plan(1804.94, "4b", Codec(), CodecOverrides(tc=512, mp=313600))
        self.assertEqual(short["options"]["parallel_segments"], 4)
        self.assertEqual(long["options"]["parallel_segments"], 8)

    def test_explicit_segment_counts_include_serial_and_override_the_service(self):
        for segments in (0, 1, 6, 32):
            with self.subTest(segments=segments):
                service = Codec(parallel_segments=segments)
                inherited = plan(1801, "4b", service, CodecOverrides(tc=256))
                self.assertEqual(inherited["options"]["parallel_segments"], segments)
                override = CodecOverrides(parallel_segments=segments)
                cfg = plan(1801, "4b", Codec(parallel_segments=2), override)
                self.assertEqual(cfg["options"]["parallel_segments"], segments)
                self.assertEqual(cfg["options"]["threads_per_segment"], 1)
                self.assertEqual(cfg["target_canvas"], 1024)
        for invalid in (-1, 33, True, 4.0, "4"):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                Codec(parallel_segments=invalid)

    def test_partial_and_explicit_options_are_preserved(self):
        manual = CodecOverrides(max_pixels=235200, allocation_power=0)
        cfg = plan(1801, "4b", Codec(target_canvas=512, num_sampled_frames=1800), manual)
        self.assertEqual((cfg["target_canvas"], cfg["max_pixels"], cfg["num_sampled_frames"]), (512, 235200, 1800))
        self.assertEqual(cfg["options"]["adaptive_pwindow_allocation_power"], 0)
        cfg = plan(1801, "4b", Codec(), CodecOverrides(tc=256))
        self.assertEqual((cfg["max_pixels"], cfg["num_sampled_frames"]), (156800, 2048))
        with self.assertRaises(ValidationError):
            CodecOverrides(tc=512, target_canvas=256)


class ProcessorTests(unittest.TestCase):
    def test_chat_end_also_stops_generation_when_checkpoint_only_sets_end_of_text(self):
        model = Mock()
        tokenizer = Mock(eos_token_id=248046)
        for ids in (248044, [248044, 248046]):
            model.generation_config.eos_token_id = ids
            self.assertEqual(stop_ids(model, tokenizer), [248044, 248046])

    def setUp(self):
        self.model = object.__new__(Model)
        self.model.processor = Mock(spatial_merge_size=3)
        self.model.processor.apply_chat_template.return_value = "rendered"
        self.model.max_length = 262144
        self.model.image_id = 42
        self.model.generate = Mock(return_value=("answer", "stop"))
        self.cfg = plan(2100, "4b", Codec())
        self.inputs = dict(image_grid_thw=np.tile([1, 18, 30], (1024, 1)),
                           patch_positions=np.empty((61440 * 9, 3), dtype=np.int32),
                           input_ids=np.array([[42] * 61440 + [1] * 17249]))
        self.model.processor.return_value = self.inputs

    def infer(self, context=102400, encoder=None):
        return self.model.infer("visible.mp4", "When?", self.cfg, context, encoder)

    def test_codec_path_and_real_grid_without_rgb_cap(self):
        result = self.infer()
        self.model.processor.assert_called_once_with(
            text="rendered", videos=["visible.mp4"], video_backend="codec", codec_config=self.cfg,
            max_pixels=156800, truncation=False, return_tensors="pt",
        )
        self.assertEqual((result["canvases"], result["visual_tokens"], result["input_tokens"]),
                         (1024, 61440, 78689))
        self.model.generate.assert_called_once_with(self.inputs, 78689)
        self.assertEqual(result["text"], "answer")

    def test_limits_fail_explicitly_and_never_change_tc(self):
        self.assertEqual((MAX_NEW_TOKENS, ANSWER_TOKENS), (1024, 1024))
        total = 79713  # 78,689 prompt tokens plus the complete 1,024-token recording answer
        for context, encoder, key, needed in ((102400, 11552, "encoder_tokens", 61440),
                                              (total - 1, None, "context_tokens", total)):
            result = self.infer(context, encoder)
            self.assertEqual((result["budget"], result["required"], result["limit"]), (key, needed, encoder or context))
            self.assertEqual(self.cfg["target_canvas"], 1024)
        self.model.max_length = total - 1
        self.assertEqual(self.infer()["limit"], total - 1)
        self.model.generate.assert_not_called()
        self.model.max_length = total
        self.assertEqual(self.infer(total, 61440)["text"], "answer")

    def test_generate_uses_the_full_recording_budget_and_respects_the_last_stop_id(self):
        model = self.model.model = Mock()
        model.generation_config.eos_token_id = 248044
        self.model.processor.tokenizer.eos_token_id = 248046
        inputs = Mock()
        inputs.to.return_value = self.inputs
        with patch.dict("sys.modules", torch=Mock(inference_mode=nullcontext), transformers=Mock()):
            for last, expected in [(12, "length"), (248046, "stop")]:
                model.generate.return_value = np.array([[1, 2] + [3] * 1023 + [last]])
                _, finish = Model.generate(self.model, inputs, 2)
                self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"], 1024)
                self.assertEqual(finish, expected)

    def test_lost_positions_or_extra_visual_placeholders_fail_closed(self):
        for key in ("patch_positions", "input_ids"):
            with self.subTest(key=key), patch.dict(self.inputs, {key: np.zeros((1, 3))}), self.assertRaises(ValueError):
                self.infer()
        self.model.generate.assert_not_called()


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_stops_the_active_job_and_next_turn_gets_a_new_process(self):
        # Exercise the real line protocol and cancellation without requiring model dependencies.
        with TemporaryDirectory() as directory:
            stub = Path(directory) / "codec_worker.py"
            stub.write_text(
                'import json, sys, time\n'
                'for line in sys.stdin:\n'
                '    if json.loads(line)["question"] == "slow": time.sleep(60)\n'
                '    print(json.dumps({"text": "reply"}), flush=True)\n'
            )
            worker = Worker(Codec(model_path=directory))
            self.addAsyncCleanup(worker.close)
            with patch("ov25_harness.codec.__file__", str(stub)):
                async def ask(question):
                    return await worker.infer(path="video.mp4", question=question, config={})

                self.assertEqual(await ask("one"), {"text": "reply"})
                proc = worker.process
                active = asyncio.create_task(ask("slow"))
                await asyncio.sleep(0)
                queued = asyncio.create_task(ask("another"))
                await asyncio.sleep(0)
                queued.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await queued
                self.assertIsNone(proc.returncode)
                active.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await active
                self.assertIsNotNone(proc.returncode)
                self.assertEqual(await ask("next"), {"text": "reply"})
                self.assertIsNot(worker.process, proc)
