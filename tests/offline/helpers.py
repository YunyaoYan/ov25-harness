from dataclasses import replace
import json
import time

import httpx

from ov25_harness import subtask as offline_subtask
from ov25_harness.config import Offline
from ov25_harness.offline.core import Subtask
from ov25_harness.offline.gated import GatedSubtask


def gated_video_qa():
    plugin = GatedSubtask()
    plugin.options = Offline(adaptive_sampling=False)
    plugin.vision_url = "http://vision.invalid/v1/chat/completions"
    plugin.planner_url = "https://planner.invalid/v1/chat/completions"
    return plugin


def frame(i):
    return dict(png=b"\x89PNG\r\n\x1a\nexample", pts=float(i), frame_index=i, fps=1)


class Recording:
    end = 100.0

    def __init__(self):
        self.decoded = []

    def indices(self, start, end, budget):
        ids = [i for i in range(101) if start <= i <= end]
        if budget == 1:
            return ids[-1:]
        if len(ids) <= budget:
            return ids
        return [ids[round(i * (len(ids) - 1) / (budget - 1))] for i in range(budget)]

    async def rgb(self, indices, pixel_budget):
        self.decoded.append((list(indices), pixel_budget))
        return [frame(i) for i in indices]


def request(mode="offline", **changes):
    req = offline_subtask.OfflineRequest(
        "\u521a\u624d10\u79d2\u62ff\u4e86\u4ec0\u4e48\uff1f",
        20.0,
        mode,
        tuple(frame(i) for i in range(25)),
        frame(20),
        Recording() if mode == "offline" else None,
        240000,
        (("\u4ed6\u662f\u8c01\uff1f", "\u4ed6\u662f\u64cd\u4f5c\u5458\u3002"),),
        None if mode == "offline" else "realtime",
        time.monotonic() + 10,
    )
    return replace(req, **changes)


def visual(task="qa", scope="available", literals=(), output="plain"):
    return dict(
        action="vision",
        task=task,
        instruction="",
        output=output,
        scope=scope,
        time_literals=list(literals),
    )


class Models:
    def __init__(self, plan, answer="A", finish="stop", planner_error=False):
        self.plan, self.answer, self.finish, self.planner_error = (
            plan,
            answer,
            finish,
            planner_error,
        )
        self.requests = []
        self.subject = Subtask(lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(self.reply), **kw))
        self.subject.key = "unit-test-key"

    async def reply(self, req):
        planner = req.url.host == "planner.invalid"
        body = json.loads(req.content)
        self.requests.append((planner, body))
        if planner and self.planner_error:
            return httpx.Response(503, json={})
        text = json.dumps(self.plan, ensure_ascii=False) if planner else self.answer
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop" if planner else self.finish,
                        "message": {"content": text},
                    }
                ]
            },
        )
