from unittest import IsolatedAsyncioTestCase

from ov25_harness.offline import rewrite
from ov25_harness.offline.planning import grounded_current
from tests.offline.helpers import Models, frame, gated_video_qa, request


class OfflineFallbackTests(IsolatedAsyncioTestCase):
    def test_current_intent(self):
        for q in (
            "What is visible right now?",
            "What is she currently doing?",
            "\u6682\u505c\u65f6\u7684\u753b\u9762\u91cc\u6709\u4ec0\u4e48\uff1f",
            "\u5f53\u524d\u753b\u9762\u91cc\u662f\u54ea\u8f86\u8f66\uff1f",
            "\u73b0\u5728\u4ed6\u5728\u505a\u4ec0\u4e48\uff1f",
            "Who is in the current frame?\nA. The host\nB. A player",
        ):
            with self.subTest(q=q):
                self.assertTrue(grounded_current(q, q))
        for q in (
            "When does the speaker say they are currently unavailable?",
            "When is a person explaining what is currently under construction?",
            "When does the slide show “current frame”?",
            "What does the sign 'right now' mean?",
            "\u5979\u5728\u4ec0\u4e48\u65f6\u5019\u8bf4\u73b0\u5728\u4e0d\u65b9\u4fbf\uff1f",
            "\u4e3b\u6301\u4eba\u8bf4“\u5f53\u524d\u753b\u9762”\u662f\u5728\u7b2c\u51e0\u79d2\uff1f",
            "What did the presenter say?\nA. right now\nB. today",
        ):
            with self.subTest(q=q):
                self.assertFalse(grounded_current(q, q))

    async def test_ov_decides_when_point_count_is_unavailable(self):
        q = "Point to what can lift heavy loads."
        for reason in ("missing", "unavailable", "malformed", "timeout"):
            with self.subTest(reason=reason):
                models = Models(
                    {"points": "unknown"}, answer="[20, 30], [40, 50], [60, 70]", planner_error=reason == "unavailable"
                )
                plugin = gated_video_qa()
                plugin.key = None if reason == "missing" else "test"
                plugin.client_factory = models.subject.client_factory
                if reason == "timeout":
                    original = models.reply

                    async def delayed(req, original=original):
                        if req.url.host == "planner.invalid":
                            raise TimeoutError()
                        return await original(req)

                    models.reply = delayed
                result = await plugin.run(
                    request(question=q, recording=None, current_frame=None, frames=(frame(0),), asked_at=0, dialogue=())
                )
                self.assertEqual(result.fields["point_count_source"], "ov_fallback")
                self.assertEqual(result.fields["points_1000"], [[20, 30], [40, 50], [60, 70]])
                self.assertEqual(sum(not ds for ds, _ in models.requests), 1)

    async def test_planner_can_still_select_one(self):
        model = Models({"points": "one"}, answer="[40,70]")
        plugin = gated_video_qa()
        plugin.key = "test"
        plugin.client_factory = model.subject.client_factory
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
        self.assertEqual(result.fields["point_count_source"], "deepseek")
        self.assertEqual(result.text, "[40,70]")

    def test_restriction_and_scene_clock_are_different(self):
        plugin = gated_video_qa()
        self.assertIsNone(plugin.offline_fallback(request(question="Only watch the final five seconds.")))
        self.assertEqual(
            plugin.offline_fallback(request(question="Why must they arrive by 3:00 pm?")).scope, "available"
        )
        self.assertEqual(
            rewrite.seconds_range("\u53ea\u770b\u7b2c4\u5230\u7b2c5\u79d2\uff0c\u8c01\u51fa\u73b0\u4e86\uff1f"),
            (4.0, 5.0),
        )
        self.assertIsNone(rewrite.seconds_range("\u6bd4\u5206\u4ece4\u52305\uff0c\u54ea\u961f\u5f97\u5206\uff1f"))
