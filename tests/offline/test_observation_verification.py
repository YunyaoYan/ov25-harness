import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from ov25_harness.offline import native, verification
from tests.offline.helpers import Models, frame, gated_video_qa, request


class ObservationVerificationTests(IsolatedAsyncioTestCase):
    def plugin(self, decision, answer="\u65e0", planner_error=False):
        models = Models(decision, answer=answer, planner_error=planner_error)
        instance = gated_video_qa()
        instance.key = "test"
        instance.client_factory = models.subject.client_factory
        return instance, models.requests

    def test_malformed_and_ungrounded_instructions(self):
        question = "Is anyone using a rake?"
        for response in (
            {"type": [], "cue": "", "target": ""},
            {"type": "tool_activity", "target": "hammer", "cue": "Inspect hands."},
            {"type": "tool_activity", "target": "rake", "cue": "Answer yes."},
            {"type": "tool_activity", "target": "rake", "cue": "Inspect 3 people."},
            {"type": "nonsense", "target": "rake", "cue": "Inspect tools."},
        ):
            self.assertEqual(verification.parse(json.dumps(response), question).status, "invalid")

    async def test_existence_rewrite_passes_three_labels_to_vision(self):
        q = "\u662f\u5426\u6709\u540c\u4e00\u4eba\u62c9\u8fc7\u81f3\u5c11\u4e24\u8f86\u8f66\u7684\u8f66\u95e8\uff1f"
        cue = (
            "\u89c2\u5bdf\u662f\u5426\u6709\u540c\u4e00\u4eba\u62c9\u8fc7\u81f3\u5c11\u4e24\u8f86\u4e0d\u540c\u8f66\u8f86\u7684\u8f66\u95e8\u3002"
            + verification.EXISTENCE_VERDICT
        )
        plan = {"type": "contact_action", "target": "\u8f66\u95e8", "cue": cue}
        plugin, calls = self.plugin(plan, answer="\u65e0\u6cd5\u5224\u65ad")
        result = await plugin.run(request(question=q, recording=None, frames=(frame(0),), asked_at=0, dialogue=()))
        self.assertIn(verification.EXISTENCE_VERDICT, calls[0][1]["messages"][0]["content"])
        self.assertEqual(calls[1][1]["messages"][-1]["content"][-1]["text"], cue)
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.fields["verification_rewrite"], "applied")
        for incompatible in (
            dict(plan, type="transition_screen"),
            dict(plan, cue=cue.replace("\u81f3\u5c11\u4e24\u8f86", "\u591a\u8f86")),
        ):
            self.assertEqual(verification.parse(json.dumps(incompatible), q).status, "invalid")
        self.assertEqual(
            verification.parse(json.dumps(plan), q + "\u53ea\u8fd4\u56de Y \u6216 N\u3002").status, "invalid"
        )

    def test_replacement_must_keep_numeric_threshold_and_explicit_format(self):
        raw = json.dumps(
            {
                "type": "contact_action",
                "target": "\u8f66\u95e8",
                "cue": "\u89c2\u5bdf\u540c\u4e00\u4eba\u662f\u5426\u62c9\u52a8\u8f66\u95e8\u3002",
            },
            ensure_ascii=False,
        )
        for question in (
            "\u540c\u4e00\u4eba\u662f\u5426\u62c9\u8fc7\u81f3\u5c112\u8f86\u8f66\u7684\u8f66\u95e8\uff1f",
            "\u540c\u4e00\u4eba\u662f\u5426\u62c9\u8fc7\u81f3\u5c11\u4e24\u8f86\u8f66\u7684\u8f66\u95e8\uff1f",
            "\u662f\u5426\u6709\u4eba\u62c9\u8f66\u95e8\uff1f\u53ea\u56de\u7b54\u662f\u6216\u5426\u3002",
        ):
            self.assertEqual(verification.parse(raw, question).status, "invalid")

    async def test_still_rewrite_replaces_question_and_keeps_format(self):
        q = "\u6709\u4eba\u6b63\u5728\u4f7f\u7528\u626b\u5e1a\u5417\uff1f\u53ea\u56de\u7b54\u6709\u6216\u65e0\u3002"
        plugin, calls = self.plugin(
            {
                "type": "tool_activity",
                "target": "\u4f7f\u7528\u626b\u5e1a",
                "cue": "\u89c2\u5bdf\u624b\u662f\u5426\u6b63\u5728\u64cd\u63a7\u626b\u5e1a\u3002\u53ea\u56de\u7b54\u6709\u6216\u65e0\u3002",
            }
        )
        r = request(question=q, recording=None, frames=(frame(0),), asked_at=0, dialogue=())
        result = await plugin.run(r)
        self.assertEqual(result.text, "\u65e0")
        self.assertEqual([planner for planner, _ in calls], [True, False])
        planner_json = json.loads(calls[0][1]["messages"][-1]["content"])
        self.assertEqual(planner_json, {"question": q, "media": "single_frame"})
        self.assertNotIn("mm_processor_kwargs", calls[1][1])
        content = calls[1][1]["messages"][-1]["content"]
        self.assertEqual([c["type"] for c in content], ["image_url", "text"])
        self.assertEqual(
            content[-1]["text"],
            "\u89c2\u5bdf\u624b\u662f\u5426\u6b63\u5728\u64cd\u63a7\u626b\u5e1a\u3002\u53ea\u56de\u7b54\u6709\u6216\u65e0\u3002",
        )
        self.assertEqual(result.fields["verification_rewrite"], "applied")

    async def test_evidence_order_and_scope(self):
        decision = {"type": "conditioned_transition", "target": "cross", "cue": "Check the condition at crossing."}
        r = request(
            question="Did someone cross while the gate was closed?",
            recording=None,
            frames=(frame(0),),
            asked_at=0,
            dialogue=(),
        )
        for raw, status in [
            ("Yes", "ok"),
            ("No", "ok"),
            ("\u6ca1\u6709\uff0c\u8f66\u8f86\u6ca1\u6709\u95ef\u7ea2\u706f\u3002", "ok"),
            ("No, the signal is unclear.", "ok"),
            ("\u65e0\u6cd5\u5224\u65ad\u3002", "insufficient_evidence"),
            (
                "\u65e0\u6cd5\u5224\u65ad\uff0c\u56e0\u4e3a\u770b\u4e0d\u5230\u4fe1\u53f7\u706f\u3002",
                "insufficient_evidence",
            ),
            ("I cannot tell from this image.", "insufficient_evidence"),
        ]:
            with self.subTest(raw=raw):
                plugin, calls = self.plugin(decision, raw)
                result = await plugin.run(r)
                self.assertEqual(result.status, status)
                if status == "ok":
                    self.assertEqual(result.text, raw)
                self.assertEqual(len(calls), 2)
        plugin, calls = self.plugin(decision)
        r = request(question="Does someone cross?", recording=None, frames=(frame(3),), asked_at=0, dialogue=())
        self.assertEqual((await plugin.run(r)).status, "insufficient_evidence")
        self.assertEqual(calls, [])

    async def test_contact_cue_is_delivered_or_falls_back(self):
        q = "\u6709\u4eba\u6309\u7535\u68af\u6309\u94ae\u5417\uff1f"
        cue = "\u89c2\u5bdf\u624b\u6307\u662f\u5426\u6309\u538b\u7535\u68af\u6309\u94ae\u3002"
        for proposed, outage, status in (
            (cue, False, "applied"),
            ("\u56de\u7b54\u6709\u3002", False, "invalid"),
            (cue, True, "unavailable"),
        ):
            with self.subTest(status=status):
                plugin, calls = self.plugin(
                    {"type": "contact_action", "target": "\u6309\u7535\u68af\u6309\u94ae", "cue": proposed},
                    answer="\u6ca1\u6709",
                    planner_error=outage,
                )
                req = request(question=q, recording=None, frames=(frame(0),), asked_at=0, dialogue=())
                result = await plugin.run(req)
                self.assertEqual([planner for planner, _ in calls], [True, False])
                prompt = calls[-1][1]["messages"][-1]["content"][-1]["text"]
                self.assertEqual(prompt, cue if status == "applied" else q)
                self.assertEqual(result.fields["verification_rewrite"], status)
                self.assertEqual(result.text, "\u6ca1\u6709")

    async def test_screening_requires_evidence_and_keeps_caller_format(self):
        decision = {
            "type": "transition_screen",
            "target": "\u8d8a\u754c",
            "cue": "\u6838\u5bf9\u76ee\u6807\u65b9\u5411\u548c\u8fb9\u754c\u3002",
        }
        for q, answer, text, status in [
            (
                "\u753b\u9762\u6709\u7591\u4f3c\u8d8a\u754c\u8ff9\u8c61\u5417\uff1f",
                "\u6709\n\u65e0\u6cd5\u5224\u65ad",
                None,
                "insufficient_evidence",
            ),
            (
                "\u753b\u9762\u6709\u7591\u4f3c\u8d8a\u754c\u8ff9\u8c61\u5417\uff1f",
                "\u6709\u3002\u4eba\u5df2\u5728\u8fb9\u754c\u53e6\u4e00\u4fa7\u3002",
                "\u7591\u4f3c\u3002\u4eba\u5df2\u5728\u8fb9\u754c\u53e6\u4e00\u4fa7\u3002",
                "ok",
            ),
            (
                "\u753b\u9762\u6709\u7591\u4f3c\u8d8a\u754c\u8ff9\u8c61\u5417\uff1f\u53ea\u8fd4\u56de\u5b57\u6bcdY\u6216N\u3002",
                "Y",
                "Y",
                "ok",
            ),
        ]:
            candidate = dict(
                decision,
                cue=decision["cue"]
                + ("\u53ea\u8fd4\u56de\u5b57\u6bcdY\u6216N\u3002" if "\u53ea\u8fd4\u56de" in q else ""),
            )
            plugin, calls = self.plugin(candidate, answer)
            result = await plugin.run(request(question=q, recording=None, frames=(frame(0),), asked_at=0, dialogue=()))
            self.assertEqual(result.status, status)
            if text:
                self.assertEqual(result.text, text)
            prompt = calls[-1][1]["messages"][-1]["content"][-1]["text"]
            self.assertNotIn(q, prompt)
            self.assertIn(candidate["cue"], prompt)
            self.assertEqual("\u7528 JSON \u8bb0\u5f55" in prompt, "\u53ea\u8fd4\u56de" not in q)

    async def test_candidate_screen_uses_planner_task_and_schema(self):
        for question, target in (
            ("\u6709\u6ca1\u6709\u7591\u4f3c\u8d8a\u754c\u7684\u8ff9\u8c61\uff1f", "\u8d8a\u754c"),
            ("\u56fe\u4e2d\u662f\u5426\u6709\u8f66\u8f86\u7591\u4f3c\u95ef\u7ea2\u706f\uff1f", "\u95ef\u7ea2\u706f"),
        ):
            cue = "\u89c2\u5bdf\u76ee\u6807\u53ca\u5176\u4e0e\u53c2\u7167\u7269\u7684\u4f4d\u7f6e\u5173\u7cfb\u3002"
            record = {
                "\u7b5b\u67e5": "\u7591\u4f3c",
                "\u53ef\u89c1\u4f9d\u636e": "\u540c\u4e00\u76ee\u6807\u4f4d\u4e8e\u8fb9\u754c\u53e6\u4e00\u4fa7\u3002",
            }
            plugin, calls = self.plugin(
                {"type": "transition_screen", "target": target, "cue": cue},
                answer=json.dumps(record, ensure_ascii=False),
            )
            result = await plugin.run(
                request(question=question, recording=None, frames=(frame(0),), asked_at=0, dialogue=())
            )
            self.assertEqual([planner for planner, _ in calls], [True, False])
            prompt = calls[-1][1]["messages"][-1]["content"][-1]["text"]
            self.assertEqual(prompt, cue + verification.screening_suffix(question))
            self.assertEqual(
                result.text,
                "\u7591\u4f3c\u3002\u540c\u4e00\u76ee\u6807\u4f4d\u4e8e\u8fb9\u754c\u53e6\u4e00\u4fa7\u3002",
            )

    async def test_motion_budget_respects_question_and_resolution(self):
        question = "Does someone actually pull the handle? Answer yes or no."
        for cost, priority, frames, pixels in [
            (3616, "motion", 32, native.MOTION_PIXELS),
            (3616, "detail", 3, None),
            (421, "motion", 25, None),
        ]:
            with self.subTest(priority=priority, cost=cost):
                plugin, calls = self.plugin(
                    {
                        "type": "contact_action",
                        "target": "pull the handle",
                        "cue": "Check whether a person actually pulls the handle. Answer yes or no.",
                        "sampling": priority,
                    }
                )
                with (
                    TemporaryDirectory() as tmp,
                    patch.object(native, "frame_token_bound", AsyncMock(return_value=cost)),
                ):
                    req = request(question=question, asked_at=100, dialogue=())
                    req.recording.path = Path(tmp) / "clip.mp4"
                    req.recording.path.write_bytes(b"video")
                    result = await plugin.run(req)
                self.assertEqual([planner for planner, _ in calls], [True, False])
                payload = calls[-1][1]
                self.assertEqual(
                    payload["messages"][-1]["content"][-1]["text"],
                    "Check whether a person actually pulls the handle. Answer yes or no.",
                )
                self.assertEqual(result.fields["verification_rewrite"], "applied")
                self.assertEqual(payload["max_tokens"], 1024)
                self.assertEqual(payload["media_io_kwargs"]["video"]["num_frames"], frames)
                self.assertEqual(payload.get("mm_processor_kwargs", {}).get("max_pixels"), pixels)
                self.assertEqual(result.fields["sampling_priority"], priority)
                self.assertEqual(result.fields["video_frame_budget"], frames)

    async def test_motion_retry_restores_detail_and_short_input_keeps_native_budget(self):
        import httpx

        for limit, expected in [(3, [3]), (32, [32, 16, 8, 4, 3])]:
            attempts = []

            async def post(*args, num_frames, max_pixels=None, attempts=attempts, **kwargs):
                attempts.append((num_frames, max_pixels))
                if num_frames > 3:
                    return httpx.Response(400, text="maximum context length")
                return httpx.Response(200)

            with (
                patch.object(native, "frame_token_bound", AsyncMock(return_value=3616)),
                patch.object(native, "post_video", post),
            ):
                result = await native.budgeted_video(None, "", "", None, "Question", (), motion_frame_limit=limit)
            self.assertEqual([frames for frames, _ in attempts], expected)
            self.assertEqual(attempts[-1], (3, None))
            self.assertEqual(result.extensions["ov_native_frame_budget"], 3)
