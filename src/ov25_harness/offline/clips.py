"""Build contiguous native video inputs using the recording's source time axis."""

import asyncio
from bisect import bisect_left, bisect_right
from contextlib import suppress
from fractions import Fraction
import json
import math
import re

import httpx

from ..recording import passthrough_option


def location_prompt(event, duration):
    return (
        f"Find this event in the video: {event}\n"
        f"The clip runs from 0 to {duration:.2f} seconds. "
        "What are its approximate start and end times in seconds? Reply with [start,end]. "
        "If the event cannot be identified, reply null."
    )


def empty_localization(raw):
    text = raw.strip().casefold()
    if text in {"null", "unknown", "insufficient_evidence", "\u8bc1\u636e\u4e0d\u8db3", "\u65e0\u6cd5\u786e\u5b9a"}:
        return True
    try:
        return json.loads(text) == []
    except ValueError:
        return False


def padded_window(target, scope):
    """Add context for viewing; keep the observed event timestamps unchanged."""
    start, end = target
    margin = min(4.0, max(1.0, 0.2 * (end - start)))
    return [max(scope[0], round(start - margin, 9)), min(scope[1], round(end + margin, 9))]


def target_window(text, duration):
    text = text.strip()
    # OV also emits two literal seconds without the surrounding JSON brackets.
    number = r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?"
    if re.fullmatch(rf"{number}\s*,\s*{number}", text):
        text = "[" + text + "]"
    span = json.loads(text)
    if (
        not isinstance(span, list)
        or len(span) != 2
        or not all(type(t) in (float, int) and math.isfinite(t) for t in span)
        or not 0 <= span[0] <= span[1] <= duration
    ):
        raise ValueError("missing or invalid target interval")
    return span


async def locate(client, plugin, path, prompt, scope, read_response, *, fps=None):
    """Always select a source-time search range; a fallback is never event evidence."""
    low, high = scope
    trace = dict(window_source="visible_scope", selected_window_s=[low, high])
    try:
        response = await plugin.send_video(client, plugin.vision_url, plugin.vision_model, path, prompt, [])
        raw = read_response(response)
        trace["locator_response"] = raw[:512]
        if empty_localization(raw):
            trace["fallback_reason"] = "empty_localization"
            return trace
        try:
            spans = json.loads(raw)
        except ValueError:
            spans = None
        if isinstance(spans, list) and len(spans) == 1 and isinstance(spans[0], list):
            raw = json.dumps(spans[0])
        duration = high - low
        # An endpoint rounded up by at most one decoded frame still identifies the last frame.
        tolerance = max(0.000001, 1 / fps) if fps and fps > 0 else 0.000001
        start, end = target_window(raw, duration + tolerance)
        if start > duration + 0.000001:
            raise ValueError("interval starts outside clip")
        if start == 0 and abs(end - duration) <= tolerance:
            trace["fallback_reason"] = "whole_scope_returned"
            return trace
        trace.update(window_source="ov_interval", selected_window_s=[min(high, low + start), min(high, low + end)])
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        trace["fallback_reason"] = "invalid_localization"
    except httpx.HTTPError:
        trace["fallback_reason"] = "locator_unavailable"
    return trace


def viewing_window(span, scope, relation):
    if relation == "during":
        return padded_window(span, scope)
    if relation == "after" and span[1] < scope[1]:
        return [max(scope[0], span[1] - 2), min(scope[1], span[1] + 16)]
    if relation == "before" and span[0] > scope[0]:
        return [max(scope[0], span[0] - 16), min(scope[1], span[0] + 2)]
    return None


async def cut_video(recording, start, end, output):
    times = recording.timestamps
    first, stop = bisect_left(times, start), bisect_right(times, end)
    if first >= stop:
        raise ValueError("no source frame in clip")
    # Frame indices also handle non-zero source PTS and clips between keyframes.
    # Recording.inspect validates constant frame rate. Set the output rate
    # explicitly so the MP4 muxer includes the entire final frame duration.
    fps = Fraction(recording.fps).limit_denominator(1000000)
    ffmpeg = getattr(recording, "ffmpeg", "ffmpeg")
    proc = await asyncio.create_subprocess_exec(
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-protocol_whitelist",
        "file",
        "-f",
        "mov",
        "-i",
        str(recording.path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-filter_threads",
        "1",
        "-vf",
        f"trim=start_frame={first}:end_frame={stop},setpts=N*{fps.denominator}/({fps.numerator}*TB)",
        "-frames:v",
        str(stop - first),
        await passthrough_option(ffmpeg),
        "cfr",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        str(output),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        if await proc.wait() or not output.stat().st_size:
            raise ValueError("cannot encode video segment")
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
    return [times[first], times[stop - 1]]
