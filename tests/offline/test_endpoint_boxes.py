import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from ov25_harness.offline.endpoint_boxes import endpoint_times, frame_pair
from tests.offline.helpers import gated_video_qa, request

QUESTION = (
    "Question: Where is the rider?\n\nThe relevant interval starts at 2 seconds and ends at 5 seconds. "
    "Return [left,top,right,bottom] from 0 to 1000.\n"
    '{"start_time":2,"start_bbox":[],"end_time":5,"end_bbox":[]}'
)


class EndpointTests(IsolatedAsyncioTestCase):
    def test_identification(self):
        for text in (
            QUESTION,
            "\u5728\u7b2c2\u79d2\u548c\u7b2c5\u79d2\u5206\u522b\u6846\u51fa\u9a91\u624b",
            "Box the rider at 2 and 5 seconds respectively.",
        ):
            self.assertEqual(endpoint_times(text), (2, 5))
        for text in (
            "Only watch from 2 to 5 seconds. Box the rider.",
            "\u4e8b\u4ef6\u53d1\u751f\u5728\u54ea\u6bb5\u65f6\u95f4\uff1f",
            "What color is the box at 2 seconds and 5 seconds respectively?",
            "Give a box on each frame from 2 to 5 seconds.",
            "\u57282\u79d2\u548c5\u79d2\u5206\u522b\u6570\u51fa\u8f66\u8f86\u6570",
            "Give a box on each frame from 1 minute to 2 minutes.",
        ):
            self.assertIsNone(endpoint_times(text))

    async def test_per_frame_requests_keep_model_boxes_in_order(self):
        req = request(question=QUESTION, dialogue=())
        req.recording.timestamps = tuple(range(101))
        with patch(
            "ov25_harness.offline.endpoint_boxes.complete",
            new_callable=AsyncMock,
            side_effect=["[10,20,30,40]", "[50,60,70,80]"],
        ) as model:
            result = await gated_video_qa().answer(None, req)
        self.assertEqual(req.recording.decoded, [([2, 5], req.max_pixels)])
        self.assertEqual(
            json.loads(result.text),
            dict(start_time=2, start_bbox=[10, 20, 30, 40], end_time=5, end_bbox=[50, 60, 70, 80]),
        )
        for call, role in zip(model.await_args_list, ("start", "end"), strict=True):
            content = call.args[2]["messages"][-1]["content"]
            self.assertEqual([p["type"] for p in content], ["image_url", "text"])
            self.assertIn("Where is the rider?", content[1]["text"])
            self.assertIn(role + " frame", content[1]["text"])
        self.assertEqual(result.fields["source_frame_indices"], [2, 5])

    def test_actual_clock_and_cursor(self):
        rec = request().recording
        rec.timestamps = (0.0, 0.12, 0.19, 0.44)
        rec.end = 0.44
        self.assertEqual(frame_pair(rec, (0.105, 0.115), 0.18), [1, 1])
        self.assertEqual(frame_pair(rec, (0, 0.19), 0.18), [])
        self.assertEqual(frame_pair(rec, (0.11, 0.39), 0.44), [1, 3])

    async def test_custom_contract_keeps_prompt_and_two_images(self):
        q = "\u57282\u79d2\u548c5\u79d2\u5206\u522b\u6846\u51fa\u9a91\u624b\uff0c\u4ee5\u50cf\u7d20\u8fd4\u56de\u3002"
        req = request(question=q, dialogue=())
        req.recording.timestamps = tuple(range(101))
        with patch(
            "ov25_harness.offline.endpoint_boxes.complete", new_callable=AsyncMock, return_value="[[1,2,3,4],[5,6,7,8]]"
        ) as model:
            result = await gated_video_qa().answer(None, req)
        parts = model.await_args.args[2]["messages"][-1]["content"]
        self.assertEqual([p["type"] for p in parts], ["image_url", "image_url", "text"])
        self.assertIn(q, parts[-1]["text"])
        self.assertEqual(result.status, "ok")
