"""Exercise codec selection and the actual clip passed to inference through the HTTP API."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from starlette.testclient import TestClient

from ov25_harness.app import build_app
from ov25_harness.recording import media_command

from .support import Chat, Engine, settings


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
class CodecApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.model = directory / "LLaVA-OneVision-2.5-4B-Instruct"
        cls.model.mkdir()
        # The first frame after 10 seconds turns white. A prefix must keep the last black frame.
        video = directory / "test.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:size=160x96:rate=12:duration=31",
            "-vf", "drawbox=c=white:t=fill:enable='gt(t,10)'", "-c:v", "libx264", str(video),
        ], check=True)
        cls.video = video.read_bytes()

    def open(self, *, enabled=True, **overrides):
        self.calls = []

        async def infer(worker, *, path, question, config):
            # Decode one gray pixel per frame while the worker still has access to the file.
            pixels = await media_command(
                "ffmpeg", "-v", "error", "-i", path, "-vf", "scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo", "-",
            )
            self.calls.append((question, config, pixels))
            # Report a typical full-size grid, above the legacy chat limit for TC256.
            tc = config["target_canvas"]
            visual = tc * (120 if config["max_pixels"] == 313600 else 60)
            return dict(text="ok", visual_tokens=visual, input_tokens=visual + 920, canvases=tc, finish_reason="stop")

        options = settings()
        if enabled:
            self.enterContext(patch("ov25_harness.codec.Worker.infer", infer))
            options = settings(subtask={"factory": "ov25_harness.codec:factory"},
                               codec={"model_path": str(self.model), **overrides})
        self.client = self.enterContext(TestClient(build_app(options, chat=Chat(), streaming=Engine())))
        session = self.client.post("/v1/sessions", json={"input_mode": "offline"})
        self.assertEqual(session.status_code, 201, session.text)
        self.root = "/v1/sessions/" + session.json()["session_id"]
        upload = self.client.post(f"{self.root}/video", content=self.video, headers={"Content-Type": "video/mp4"})
        self.assertEqual(upload.status_code, 201, upload.text)
        self.assertEqual(upload.json()["source_frames"], 372)
        self.after = 0

    def ask(self, **kwargs):
        response = self.client.post(f"{self.root}/text", json={"text": "What color?", **kwargs})
        self.assertEqual(response.status_code, 200, response.text)
        rows = self.client.get(f"{self.root}/results", params={"after": self.after, "wait": 5}).json()["results"]
        row, = rows
        self.assertEqual((row["status"], row["text"]), ("ok", "ok"), row)
        self.after = row["seq"]
        question, config, _ = self.calls[-1]
        self.assertEqual(question, "What color?")
        plan = config["target_canvas"], config["max_pixels"], config["num_sampled_frames"]
        self.assertEqual(tuple(row["codec"][k] for k in ("tc", "mp", "num_sampled_frames")), plan)
        self.assertEqual(row["codec"]["parallel_segments"], config["options"]["parallel_segments"])
        self.assertEqual(row["codec"]["canvases"], plan[0])
        if plan[:2] == (256, 313600):
            self.assertEqual(row["codec"]["visual_tokens"], 30720)
        return plan

    def test_duration_and_pixels_follow_the_visible_recording(self):
        self.open()
        self.assertEqual(self.ask(), (256, 313600, 2048))
        self.assertEqual(self.calls[-1][1]["options"]["parallel_segments"], 4)
        full = self.calls[-1][2]
        self.assertEqual(len(full), 372)
        self.assertGreater(min(full[121:]), 240)
        self.assertEqual(self.ask(t=10.05), (64, 313600, 512))
        prefix = self.calls[-1][2]
        self.assertEqual(len(prefix), 121)
        self.assertLess(max(prefix), 15)

    def test_question_overrides_take_precedence_per_field_and_expire(self):
        self.open(tc=96, mp=235200, parallel_segments=6)
        self.assertEqual(self.ask(codec={"tc": 128, "mp": 156800}), (128, 156800, 1024))
        self.assertEqual(self.calls[-1][1]["options"]["parallel_segments"], 6)
        self.assertEqual(self.ask(codec={"target_canvas": 256, "parallel_segments": 0}), (256, 235200, 2048))
        self.assertEqual(self.calls[-1][1]["options"]["parallel_segments"], 0)
        self.assertEqual(self.ask(codec={"num_sampled_frames": 500, "allocation_power": 0}), (96, 235200, 500))
        self.assertEqual(self.calls[-1][1]["options"]["parallel_segments"], 6)
        self.assertEqual(self.calls[-1][1]["options"]["adaptive_pwindow_allocation_power"], 0)
        self.assertEqual(self.ask(), (96, 235200, 768))
        self.assertEqual(self.calls[-1][1]["options"]["adaptive_pwindow_allocation_power"], 1)

    def test_invalid_or_privileged_options_are_rejected_before_inference(self):
        self.open()
        for options in ({"tc": 0}, {"mp": -1}, {"tc": True}, {"num_sampled_frames": 0},
                        {"parallel_segments": -1}, {"parallel_segments": 33}, {"parallel_segments": False},
                        {"parallel_segments": 4.0}, {"parallel_segments": "4"}, {"threads_per_segment": 2},
                        {"model_path": "elsewhere"}, {"encoder_tokens": 99999}, {"typo": 1}):
            with self.subTest(options=options):
                response = self.client.post(f"{self.root}/text", json={"text": "Color?", "codec": options})
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.calls, [])

    def test_an_override_on_a_non_codec_recording_is_rejected(self):
        self.open(enabled=False)
        for options in ({"tc": 128}, {"parallel_segments": 4}):
            response = self.client.post(f"{self.root}/text", json={"text": "Color?", "codec": options})
            self.assertEqual(response.status_code, 422)

    def test_codec_options_do_not_apply_to_live_questions(self):
        self.open()
        session = self.client.post("/v1/sessions", json={"input_mode": "live", "offline_subtask": True})
        self.assertEqual(session.status_code, 201, session.text)
        root = "/v1/sessions/" + session.json()["session_id"]
        for options in ({"tc": 128}, {"parallel_segments": 4}):
            response = self.client.post(f"{root}/text", json={"text": "Color?", "t": 1, "codec": options})
            self.assertEqual(response.status_code, 422)
        self.assertEqual(self.calls, [])
