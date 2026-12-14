"""Extract verbatim viewing cues for Chinese event-relative questions."""

import json
import re

import httpx

from .language import ZH

QUESTION = re.compile(ZH["question"])
# Look for an event-relative clause, not an absolute position such as the start of the video
# or a spatial suffix such as behind the subject. DeepSeek may abstain on any match.
EVENT = re.compile(ZH["event"])
AMBIGUOUS_OPTIONS = re.compile(ZH["ambiguous_options"])
INSTRUCTION = ZH["temporal_instruction"]


def eligible(stem):
    return bool(QUESTION.search(stem) and EVENT.search(stem) and not AMBIGUOUS_OPTIONS.search(stem))


async def extract(client, plugin, stem, options, *, for_window):
    instruction = INSTRUCTION
    expected = {"anchor", "target"}
    if for_window:
        expected.add("relation")
        instruction += ZH["temporal_window"]
    else:
        instruction += ZH["temporal_extract"]
    payload = dict(
        model=plugin.planner_model,
        temperature=0,
        max_tokens=180,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": instruction}, {"role": "user", "content": stem}],
    )
    try:
        raw = await plugin.ask_planner(client, payload)
        data = json.loads(raw)
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
        return None, "planner_failed"
    if not data:
        return None, "abstained"
    if not isinstance(data, dict) or set(data) != expected:
        return None, "invalid_spans"
    anchor, target = data["anchor"], data["target"]
    for span in (anchor, target):
        if (
            not isinstance(span, str)
            or not 2 <= len(span) <= 140
            or span not in stem
            or "\n" in span
            or any(opt and opt in span for opt in options)
        ):
            return None, "invalid_spans"
    if not any(
        i.end() <= j.start() or j.end() <= i.start()
        for i in re.finditer(re.escape(anchor), stem)
        for j in re.finditer(re.escape(target), stem)
    ):
        return None, "overlapping_spans"
    if for_window and data["relation"] not in ("during", "before", "after"):
        return None, "invalid_relation"
    return data, "accepted"


async def viewing_cue(client, plugin, stem, options):
    parts, status = await extract(client, plugin, stem, options, for_window=False)
    if parts is None:
        return "", status
    return (
        f"\u53c2\u7167\u4e8b\u4ef6\uff1a{parts['anchor']}\n\u8981\u770b\u7684\u7ec6\u8282\uff1a{parts['target']}",
        status,
    )
