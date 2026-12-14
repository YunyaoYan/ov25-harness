"""Exercise the public offline factory with still-image box prompts and real HTTP serialization."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase

import httpx

from ov25_harness import config, subtask
from ov25_harness.offline import meta_rules
from ov25_harness.offline.grounding_format import canonical_vectors, read_labeled

from .helpers import frame, request

EMPTY = '{"bbox_2d":null}'
BOX = '{"bbox_2d":[210,145,720,910],"label":"cup"}'
ONE = "\u8bf7\u6846\u51fa\u676f\u5b50\u3002"


class StillBoxes(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bodies = []
        self.replies = []
        http = httpx.AsyncClient(transport=httpx.MockTransport(self.reply))
        self.addAsyncCleanup(http.aclose)
        self.slots = asyncio.Semaphore(1)
        settings = config.Settings(chat=dict(kind="openai", url="http://vision.invalid/v1", model="ov"))
        host = SimpleNamespace(http=http, chat=SimpleNamespace(slots=self.slots), settings=settings)
        self.plugin = subtask.load("ov25_harness.offline:factory", host)

    def reply(self, req):
        self.assertEqual(req.url.host, "vision.invalid")
        self.assertTrue(self.slots.locked())
        self.bodies.append(json.loads(req.content))
        response = self.replies.pop(0)
        if isinstance(response, int):
            return httpx.Response(response)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": response}}]})

    async def ask(self, question, *replies, **kwargs):
        self.bodies.clear()
        self.replies = list(replies)
        req = request(
            question=question, dialogue=(), frames=(frame(7),), asked_at=7, current_frame=None, recording=None, **kwargs
        )
        result = await self.plugin.run(req)
        self.assertEqual(self.replies, [])
        return result

    async def test_one_success_needs_no_extra_calls(self):
        result = await self.ask(ONE, BOX)
        self.assertEqual(result.fields["box_1000"], [210, 145, 720, 910])
        self.assertNotIn("box_recovery", result.fields)

    async def test_missing_or_invalid_single_box(self):
        for initial in (EMPTY, '{"bbox_2d":[[1,2,3,4]]}', '{"bbox_2d":', '{"bbox_2d":[1,2,1,3],"label":"cup"}'):
            with self.subTest(initial=initial):
                result = await self.ask(ONE, initial, "\u662f\u3002", BOX)
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.fields["box_recovery"], "relocalized")
                self.assertEqual(result.fields["source_frame_indices"], [7])
                self.assertEqual(result.fields["grounding_matches"], [json.loads(BOX)])
                parts = [body["messages"][0]["content"] for body in self.bodies]
                self.assertEqual(len({p[0]["image_url"]["url"] for p in parts}), 1)
                self.assertTrue(all(ONE in p[-1]["text"] for p in parts))
                self.assertNotIn("bbox_2d", parts[1][-1]["text"])
                self.assertNotEqual(parts[0][-1]["text"], parts[2][-1]["text"])

    async def test_empty_list_retries_with_many_contract(self):
        boxes = [json.loads(BOX), {"bbox_2d": [1, 2, 3, 4], "label": "plate"}]
        result = await self.ask(
            "\u8bf7\u6846\u51fa\u676f\u5b50\u548c\u76d8\u5b50\u3002", "[]", "\u662f", json.dumps(boxes)
        )
        self.assertEqual(result.fields["grounding_matches"], boxes)
        self.assertEqual(result.fields["output_contract"], "labeled_many")
        self.assertEqual(self.bodies[-1]["max_tokens"], 1024)

    async def test_negative_or_uncertain_verdict_never_forces_a_box(self):
        for verdict in ("No.", "I cannot tell", "yes or no", 503):
            with self.subTest(verdict=verdict):
                result = await self.ask("Box the cup.", EMPTY, verdict)
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.fields["grounding_matches"], [])
        result = await self.ask("Box all cups.", "invalid", "no")
        self.assertEqual(json.loads(result.text), [])
        self.assertEqual(result.fields["grounding_matches"], [])

    async def test_original_error_survives_an_invalid_retry(self):
        for bad in ("invalid", '{"bbox_2d":[5,0,3,4],"label":"cup"}', 503):
            with self.subTest(bad=bad):
                result = await self.ask("Box the cup.", "invalid", "yes", bad)
                self.assertEqual(result.status, "invalid_visual_format")
                self.assertNotIn("grounding_matches", result.fields)

    async def test_no_retry_for_explicit_arrays_points_or_expired_requests(self):
        result = await self.ask("Box the cup. Return [left,top,right,bottom] in 0-1000 units.", "[]")
        self.assertEqual(json.loads(result.text), [])
        result = await self.ask("Point to the cup.", "invalid")
        self.assertEqual(result.status, "invalid_visual_format")
        result = await self.ask(ONE, deadline=time.monotonic() - 1)
        self.assertEqual(result.status, "request_timeout")

    def test_box_intent_preserves_other_questions(self):
        for q in (
            "\u5e2e\u6211\u628a\u732b\u6846\u8d77\u6765",
            "\u8bf7\u5708\u51fa\u53f3\u8fb9\u7684\u732b",
            "\u6846\u9009\u7ea2\u8272\u65b9\u5757",
        ):
            self.assertEqual(meta_rules.match(q).output, "labeled_one")
        for q in (
            "\u6211\u624b\u91cc\u62ff\u7684\u662f\u4ec0\u4e48\uff1f",
            "\u732b\u5728\u54ea\u91cc\uff1f",
            "\u8bf7\u4e0d\u8981\u6846\u51fa\u732b",
            "\u8bf7\u6846\u51fa\u732b\u5e76\u63cf\u8ff0\u5b83",
            "Box the cup and then count the people.",
            "Box the cup. Return XML.",
        ):
            self.assertIsNone(meta_rules.match(q))
        for q in ("\u8bf7\u6846\u51fa\u676f\u5b50\u548c\u76d8\u5b50", "Box the cup and the plate."):
            self.assertEqual(meta_rules.match(q).output, "labeled_many")
        for q in (
            "Box the toy between the cup and the plate.",
            "\u6846\u51fa\u676f\u5b50\u548c\u76d8\u5b50\u4e4b\u95f4\u7684\u52fa\u5b50",
        ):
            rule = meta_rules.match(q)
            self.assertTrue(rule is None or rule.output != "labeled_many")

    def test_coordinates_must_bound_an_area_after_normalization_and_rounding(self):
        for vector in ([1, 2, 1, 4], [0, 0, 5, 0], [4, 2, 1, 5], [True, 0, 1, 2]):
            with self.assertRaises(ValueError):
                canonical_vectors([vector], "box")
        with self.assertRaises(ValueError):
            read_labeled('{"bbox_2d":[0.001,0,0.0011,1],"label":"cup"}', "box", "labeled_one")
