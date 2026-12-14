"""Spatial grounding on the two explicitly requested video frames."""

from bisect import bisect_left, bisect_right
from dataclasses import replace
import json
import re

from ..subtask import OfflineResult
from .core import Plan, brief_history, complete, failure, vision_body, visual_result
from .grounding_format import canonical_vectors

NUMBER = r"-?\d+(?:\.\d+)?"
SECOND = r"(?:seconds?\b|secs?\b|s\b|\u79d2\u949f?)"
TIMED = re.compile(rf"(?<![\d.:])({NUMBER})\s*{SECOND}", re.I)
BOX = re.compile(
    r"\bbounding box(?:es)?\b|\bbbox(?:es)?\b|\bbox (?:the|each|a|both)\b|"
    r"\b(?:draw|return|give|report) (?:one |a |two )?box(?:es)?\b|\u6846\u51fa|\u753b\u6846|\u8fb9\u754c\u6846|\u65b9\u6846|\u7ed9.{0,4}\u6846",
    re.I,
)
PAIR = re.compile(
    r"\b(?:both endpoints|each timestamp|each of (?:the |these )?two (?:timestamps|frames)|"
    r"first and last frames?|start and end frames?|respectively)\b|\u5206\u522b|\u9996\u672b|\u9996\u5c3e|\u5404(?:\u7ed9|\u753b|\u6846)",
    re.I,
)


def endpoint_times(question):
    keyed = []
    for role in ("start", "end"):
        values = re.findall(rf'"{role}_time"\s*:\s*({NUMBER})(?=\s*[,}}])', question, re.I)
        if len(values) == 1 and f'"{role}_bbox"' in question:
            keyed.append(float(values[0]))
    if len(keyed) == 2:
        return tuple(keyed)
    if (
        not BOX.search(question)
        or not PAIR.search(question)
        or re.search(
            r"minutes?|hours?|\u5206\u949f|\u5c0f\u65f6|\d:\d\d|every frame|each frame throughout|\u9010\u5e27|\u6bcf\u4e00?\u5e27\u90fd",
            question,
            re.I,
        )
    ):
        return None
    seconds = TIMED.findall(question)
    if len(seconds) == 2:
        return tuple(map(float, seconds))
    interval = re.search(
        rf"(?<![\d.:])({NUMBER})\s*(?:to\b|and\b|\u5230|\u81f3|\u548c|[-–])\s*\u7b2c?({NUMBER})\s*{SECOND}",
        question,
        re.I,
    )
    if len(seconds) == 1 and interval:
        return tuple(map(float, interval.groups()))
    return None


def frame_pair(recording, times, cursor):
    stamps = recording.timestamps
    visible = bisect_right(stamps, cursor)
    if not visible or times[0] < 0 or times[1] > min(cursor, recording.end) + 0.000001:
        return []
    indices = []
    for second in times:
        right = bisect_left(stamps, second, 0, visible)
        candidates = range(max(0, right - 1), min(visible, right + 1))
        indices.append(min(candidates, key=lambda i: abs(stamps[i] - second)))
    return indices


def single_box_target(question):
    # Split only the four-field xyxy/1000 contract. Other schemas travel intact.
    stem, _, schema = question.rpartition("{")
    if not schema or "{" not in question:
        # Plain two-instant requests can use the standard endpoint response. Keep
        # caller-specified output formats on the joint two-image route.
        custom = re.search(
            r"pixels?|coordinates?|format|json|return only|\[|\u5750\u6807|\u50cf\u7d20|\u683c\u5f0f|\u53ea\u8f93\u51fa|\u53ea\u8fd4\u56de",
            question,
            re.I,
        )
        return None if custom else question
    if set(re.findall(r'"(\w+)"\s*:', schema)) != {"start_time", "start_bbox", "end_time", "end_bbox"}:
        return None
    if not re.search(r"0\s*(?:to|[-–])\s*1000", stem, re.I) or not re.search(
        r"\[\s*(?:x1|left)\s*,\s*(?:y1|top)\s*,", stem, re.I
    ):
        return None
    # Keep the entire target description up to the separate timing instructions.
    target, separator, _ = re.sub(r"^Question:\s*", "", stem, flags=re.I).partition(
        "\n\nThe relevant interval starts at "
    )
    if separator and target.strip():
        return target.strip()
    return stem.strip() or None


async def answer_endpoints(plugin, client, request, times, *, as_written=False):
    if times[1] < times[0]:
        return failure(request, "clarification")
    ids = frame_pair(request.recording, times, request.asked_at)
    if not ids:
        return failure(request, "insufficient_evidence")
    try:
        unique = await request.recording.rgb(list(dict.fromkeys(ids)), request.max_pixels)
        by_id = {frame["frame_index"]: frame for frame in unique}
        frames = [by_id[i] for i in ids]
    except (ValueError, OSError, RuntimeError, KeyError):
        return failure(request, "insufficient_evidence")
    plan = Plan("vision", task="box", scope="range", times=times, output="requested")
    history = brief_history(request.dialogue)
    fields = dict(
        selection_route="endpoint_boxes",
        evidence_scope="range",
        ov_capabilities=["box"],
        source_frame_indices=ids,
        source_window_s=[frame["pts"] for frame in frames],
        requested_window_s=list(times),
    )
    target = None if as_written else single_box_target(request.question)
    if target is None:
        # A caller can ask for pixel coordinates, extra fields or another layout.
        note = "Image 1 is the start frame and image 2 is the end frame. Locate the target independently in each."
        body = vision_body(request, replace(plan, instruction=note), frames, plugin.vision_model, history)
        try:
            raw = await complete(client, plugin.vision_url, body)
        except (ValueError, KeyError, IndexError, TypeError):
            return failure(request, "invalid_visual_format")
        result = visual_result(request, plan, raw, frames)
        result.fields.update(fields)
        return result
    result = {}
    for role, second, frame in zip(("start", "end"), times, frames, strict=True):
        prompt = (
            f"This is the given {role} frame at {second} seconds.\n{target}\n"
            "Use the event description to identify the subject. Draw its bounding box in this image. "
            "Return only [left,top,right,bottom] as integers between 0 and 1000, origin top left."
        )
        body = vision_body(replace(request, question=prompt), plan, [frame], plugin.vision_model, history)
        try:
            raw = await complete(client, plugin.vision_url, body)
            box = json.loads(raw)
            if box is None:
                error = failure(request, "insufficient_evidence")
                error.fields.update(fields, failed_endpoint=role)
                return error
            (box,) = canonical_vectors([box], "box")
        except (ValueError, KeyError, IndexError, TypeError):
            error = failure(request, "invalid_visual_format")
            error.fields.update(fields, failed_endpoint=role)
            return error
        result[role + "_time"] = second
        result[role + "_bbox"] = box
    return OfflineResult(json.dumps(result, separators=(",", ":")), "ok", task="offline_box_v1", fields=fields)
