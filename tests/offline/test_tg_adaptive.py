"""Tests at the temporal-video boundary; no model credentials required."""

from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import httpx

from ov25_harness.config import Chat, Offline
from ov25_harness.offline import native
from ov25_harness.offline.tg_sampling import select_indices

CHAT = Chat(context_tokens=196608, encoder_tokens=140000)


class AdaptiveTemporalTests(IsolatedAsyncioTestCase):
    async def send(self, seconds=225, *, content=False, legacy=False, selected=None, status=200):
        recording = SimpleNamespace(path=Path("never_open.mp4"), timestamps=range(seconds * 25), fps=25.0)
        q = "What time is the first change? Return only [start,end] in seconds."
        client = AsyncMock()
        client.post.return_value = httpx.Response(
            status, text="maximum context length", request=httpx.Request("POST", "http://ov")
        )
        options = Offline(tg_adaptive=not legacy, tg_content=content)
        if isinstance(selected, Exception):
            pick = AsyncMock(side_effect=selected)
        else:
            pick = AsyncMock(return_value=selected)
        with (
            patch.object(native, "video_dimensions", return_value=(1920, 1080)),
            patch.object(native, "content_frames", pick),
            patch.object(native, "post_video", wraps=native.post_video) as post,
        ):
            if not selected or isinstance(selected, Exception):
                post.return_value = client.post.return_value
            if status == 400:
                with self.assertRaises(native.VideoBudgetError):
                    await native.temporal_video(client, "http://ov", "ov", recording, q, [], chat=CHAT, options=options)
                post.assert_awaited_once()
                return
            result = await native.temporal_video(
                client, "http://ov", "ov", recording, q, [], chat=CHAT, options=options
            )
            post.assert_awaited_once()
            self.assertEqual(post.await_args.args[4], q)
            plan = result.extensions["tg_sampling"]
            self.assertEqual(post.await_args.kwargs["num_frames"], plan["frames"])
            self.assertEqual(post.await_args.kwargs["max_pixels"], plan["max_pixels"])
            self.assertLessEqual(plan["planned_visual_tokens"], plan["visual_token_budget"])
            self.assertEqual(plan["frames"] % 2, 0)
            if legacy or not content:
                pick.assert_not_awaited()
            return plan, client

    async def test_tiers_and_token_limits(self):
        for seconds, frames in [(20, 80), (40, 80), (120, 192), (225, 224), (390, 390), (600, 512), (900, 768)]:
            plan, _ = await self.send(seconds)
            self.assertEqual(plan["frames"], frames)
            self.assertEqual(plan["strategy"], "adaptive_uniform")
        for seconds in (1801, 3600, 5400):
            plan, _ = await self.send(seconds)
            self.assertLessEqual(plan["planned_visual_tokens"] + 11 * plan["frames"], 140000)

    async def test_legacy_and_decode_fallback(self):
        self.assertEqual((await self.send(120, legacy=True, content=True))[0]["frame_cap"], 128)
        plan, _ = await self.send(40, content=True, selected=TimeoutError())
        self.assertEqual(plan["strategy"], "adaptive_uniform")
        self.assertEqual(plan["fallback_reason"], "TimeoutError")
        await self.send(status=400)

    async def test_nonuniform_indices_preserve_source_clock(self):
        indices = [0, 3, 11, 18, 22, 32, 40, 49]
        plan, client = await self.send(2, content=True, selected=(indices, [b"jpeg"] * 8, 3))
        payload = client.post.await_args.kwargs["json"]
        video = payload["media_io_kwargs"]["video"]
        self.assertEqual(video["frames_indices"], indices)
        self.assertEqual(video["total_num_frames"], 50)
        self.assertEqual(video["fps"], 25)
        self.assertFalse(video["do_sample_frames"])
        self.assertEqual(plan["strategy"], "adaptive_content")

    async def test_inherits_qa_setting_and_content_is_opt_in(self):
        rec = SimpleNamespace(path=Path("unused.mp4"), timestamps=range(6000), fps=30.0)
        with (
            patch.object(native, "video_dimensions", return_value=(1920, 1080)),
            patch.object(native, "content_frames", new_callable=AsyncMock) as pick,
            patch.object(
                native, "post_video", return_value=httpx.Response(200, request=httpx.Request("POST", "http://ov"))
            ),
        ):
            out = await native.temporal_video(None, "http://ov", "ov", rec, "When?", [], chat=CHAT, options=Offline())
            self.assertEqual(out.extensions["tg_sampling"]["frames"], 200)
            pick.assert_not_awaited()

    def test_static_and_motion_selection(self):
        positions = list(range(101))
        scores = [0.0] * 101
        self.assertEqual(select_indices(positions, scores, 6), ([0, 20, 40, 60, 80, 100], 0))
        scores[16] = 10
        scores[18] = 6
        scores[41] = 99
        self.assertEqual(select_indices(positions, scores, 6), ([0, 16, 40, 60, 80, 100], 1))
