"""Exercise the public factory using the real request and recording contracts."""

import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx

from ov25_harness import config, subtask
from ov25_harness.recording import Recording

from .helpers import frame, request

FACTORY = "ov25_harness.offline:factory"
TEXT = "https://text.invalid/v1/chat/completions"
VISION = "http://vision.invalid/v1/chat/completions"
KEY_NAME = "OV25_TEST_PLANNER_KEY"


class FactoryTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.host = SimpleNamespace(
            chat=SimpleNamespace(slots=asyncio.Semaphore(1)),
            http=httpx.AsyncClient(transport=httpx.MockTransport(self.reply)),
        )
        self.addAsyncCleanup(self.host.http.aclose)
        self.answer = "A"

    def load(self, *, planner=False, key_env="", kind="openai", **options):
        self.host.settings = config.Settings(
            chat=dict(
                kind=kind,
                url="http://vision.invalid/v1/",
                model="vision-model",
                context_tokens=196608,
                encoder_tokens=140000,
            ),
            subtask=dict(factory=FACTORY),
            offline=options,
            rewrite=dict(enabled=planner, api_key_env=key_env, url=TEXT, model="text-model"),
        )
        return subtask.load(self.host.settings.subtask.factory, self.host)

    async def reply(self, req):
        body = json.loads(req.content)
        self.calls.append((str(req.url), body))
        if str(req.url) == TEXT:
            self.assertNotIn("image_url", req.content.decode())
            self.assertNotIn("video_url", req.content.decode())
            self.assertEqual(body["model"], "text-model")
            self.assertEqual(req.headers.get("authorization"), "Bearer test")
            return httpx.Response(503)
        self.assertEqual(str(req.url), VISION)
        self.assertTrue(self.host.chat.slots.locked())
        self.assertNotIn("authorization", req.headers)
        self.assertEqual(body["model"], "vision-model")
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": self.answer}}]})

    async def test_missing_key_disabled_or_unavailable_planner_still_reaches_vision(self):
        self.answer = "[300,450]"
        for enabled, env, expected in (
            (False, {KEY_NAME: "test"}, [VISION]),
            (True, {}, [VISION]),
            (True, {KEY_NAME: "test"}, [TEXT, VISION]),
        ):
            with self.subTest(enabled=enabled, configured=bool(env)), patch.dict(os.environ, env, clear=True):
                self.calls.clear()
                plugin = self.load(planner=enabled, key_env=KEY_NAME)
                result = await plugin.run(
                    request(
                        question="Point to what can lift heavy loads.",
                        recording=None,
                        frames=(frame(0),),
                        current_frame=None,
                        asked_at=0,
                        dialogue=(),
                    )
                )
                self.assertEqual([url for url, _ in self.calls], expected)
                self.assertEqual(result.status, "ok")
                self.assertFalse(self.host.http.is_closed)

    async def test_time_question_uses_one_whole_video_request_with_unchanged_prompt(self):
        question = 'When does the runner start? Return {"start_time": <number>, "end_time": <number>}'
        self.answer = '{"start_time": 2, "end_time": 4}'
        with TemporaryDirectory() as td:
            path = Path(td) / "input.mp4"
            path.write_bytes(b"video")
            rec = Recording(path, 25.0, tuple(i / 25 for i in range(500)), size=(1920, 1080))
            with patch("ov25_harness.offline.native.video_dimensions", return_value=rec.size):
                result = await self.load().run(request(recording=rec, asked_at=rec.end, dialogue=(), question=question))
        self.assertEqual(result.status, "ok")
        self.assertEqual(len(self.calls), 1)
        payload = self.calls[0][1]
        self.assertEqual(payload["max_tokens"], 1024)
        self.assertEqual(payload["media_io_kwargs"]["video"]["num_frames"], 80)
        self.assertEqual(result.fields["tg_sampling"]["strategy"], "adaptive_uniform")
        media, text = payload["messages"][-1]["content"]
        self.assertTrue(media["video_url"]["url"].startswith("data:video/mp4;base64,"))
        self.assertEqual(text["text"], question)

    async def test_fake_and_default_stay_direct(self):
        self.assertIsInstance(self.load(kind="fake"), subtask.DirectSubtask)
        self.assertIsInstance(subtask.load("", self.host), subtask.DirectSubtask)
        self.assertFalse(self.calls)

    async def test_real_recording_qa_and_endpoint_frames(self):
        """Decode a real MP4 through Recording. Only the model HTTP response is stubbed."""
        import shutil

        from ov25_harness.recording import media_command

        from .test_endpoint_boxes import QUESTION

        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("needs ffmpeg and ffprobe")
        with TemporaryDirectory() as td:
            path = Path(td) / "input.mp4"
            await media_command(
                "ffmpeg",
                "-loglevel",
                "error",
                "-nostdin",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:size=320x240:rate=10:duration=6",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                path,
            )
            rec = await Recording.inspect(path)
            plugin = self.load()
            q = "What color is the background?\nA. Blue\nB. Yellow"
            qa = await plugin.run(request(question=q, recording=rec, asked_at=rec.end, dialogue=()))
            self.assertEqual((qa.status, qa.text), ("ok", "A"))
            self.assertEqual(len(self.calls), 1)
            self.assertEqual(self.calls[0][1]["messages"][-1]["content"][-1]["text"], q)
            self.assertEqual(self.calls[0][1]["media_io_kwargs"]["video"]["num_frames"], 24)
            self.assertEqual(self.calls[0][1]["max_tokens"], 1024)
            self.calls.clear()
            self.answer = "[100, 200, 300, 400]"
            sg = await plugin.run(request(question=QUESTION, recording=rec, asked_at=rec.end, dialogue=()))
            self.assertEqual(sg.status, "ok")
            self.assertEqual(list(sg.fields["source_frame_indices"]), [20, 50])
            self.assertEqual(len(self.calls), 2)
            for _url, payload in self.calls:
                self.assertIn("image_url", payload["messages"][-1]["content"][0])
