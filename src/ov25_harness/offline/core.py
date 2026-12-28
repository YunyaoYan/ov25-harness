"""Execute one bounded visual request, with optional text planning."""

import asyncio
import base64
from dataclasses import replace
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

import httpx

from ..config import Offline
from ..locale import Locale
from ..subtask import OfflineResult
from ..video_input import ANSWER_TOKENS
from . import point_enumeration, reference_point, rewrite
from .clips import cut_video, locate, location_prompt, viewing_window
from .grounding_format import (
    BOX_INTEGER_SCALE,
    canonical_vectors,
    labeled_prompt,
    read_labeled,
    same_array,
    training_prompt,
)
from .native import VideoBudgetError, budgeted_video, temporal_video
from .planning import OFFLINE_SCOPE_GUIDANCE, PLANNER, TEMPLATES, Plan, grounded_current, parse_plan

UNCLEAR = "INSUFFICIENT_EVIDENCE"


def brief_history(dialogue):
    # Preserve complete most-recent turns, leaving room for images and the actual question.
    kept, size = [], 0
    for question, answer in reversed(dialogue):
        size += len(question) + len(answer)
        if size > 1800:
            break
        kept.append((question, answer))
    return kept[::-1]


_LOCALE = Locale(("en", "zh"))


def failure(request, status):
    language = _LOCALE.pick(request.question)
    return OfflineResult(_LOCALE.message(language, "offline_" + status), status)


def paired_indices(recording, start, stop, uniform):
    # Spread pairs across the entire allowed interval, retaining a short baseline
    # within each pair for observing the direction of a change.
    if len(uniform) != MAX_IMAGES:
        return uniform
    pairs = MAX_IMAGES // 2
    width = (stop - start) / pairs
    separation = min(1.5, width / 2)
    indices = []
    for group in range(pairs):
        centre = start + (group + 0.5) * width
        for offset in (-separation / 2, separation / 2):
            indices.extend(recording.indices(start, centre + offset, 1))
    if len(set(indices)) != len(uniform):
        return uniform
    return indices


async def select_frames(request, plan, motion_pairs=False):
    live = request.input_mode == "live"
    if not live and request.recording is None:
        # An uploaded still has one original image and no recording timeline.
        if (
            len(request.frames) == 1
            and plan.scope in ("available", "current")
            and plan.task != "time"
            and 0 <= request.frames[0]["pts"] <= request.asked_at
        ):
            return [request.frames[0]]
        return []
    end = request.asked_at if live else min(request.asked_at, request.recording.end)
    if not math.isfinite(end) or end < 0:
        return []
    start, stop, n = 0.0, end, MAX_IMAGES
    if plan.scope == "current":
        if live:
            f = request.current_frame
            return [f] if f is not None and 0 <= end - f["pts"] <= 2.5 else []
        n = 1
    elif plan.scope == "at":
        (stop,) = plan.times
        if stop > end:
            return []
        n = 1
    elif plan.scope == "last":
        start = max(0.0, end - plan.times[0])
    elif plan.scope == "range":
        start, requested_end = plan.times
        stop = min(end, requested_end)
    if start > stop:
        return []
    if live:
        frames = [f for f in request.frames if start <= f["pts"] <= stop]
        if n == 1:
            return frames[-1:]
        if len(frames) <= n:
            return frames
        return [frames[round(i * (len(frames) - 1) / (n - 1))] for i in range(n)]
    ids = request.recording.indices(start, stop, n)
    if motion_pairs and plan.state_change and n == MAX_IMAGES:
        ids = paired_indices(request.recording, start, stop, ids)
    return await request.recording.rgb(ids, request.max_pixels) if ids else []


def array_visual_plan(plan):
    if plan.output == "normalized":
        return replace(plan, instruction="")
    output = "labeled_many" if plan.array_contract.many else "labeled_one"
    return replace(plan, instruction="", output=output)


def visual_prompt(request, plan, frames, *, question=None):
    notes = []
    if plan.instruction:
        notes.append(plan.instruction)
    if plan.visual_question is None and plan.task in ("attribute", "summary"):
        notes.append(TEMPLATES[plan.task])
    if plan.task == "time" and frames:
        notes.append("Image times in seconds: " + str([round(f["pts"], 3) for f in frames]))
    if plan.output == "seconds":
        notes.append("Return [start,end] as a JSON array in seconds.")
    notes.append(request.question if question is None else question)
    if plan.output == "normalized" and plan.task == "box":
        notes.append(f"Return only [left,top,right,bottom]. {BOX_INTEGER_SCALE}")
    if plan.output == "normalized_many" and plan.task == "point":
        cue = point_enumeration.observation(request.question)
        if cue:
            notes.append(cue)
            if cue == point_enumeration.EN_CUE:
                notes.append(point_enumeration.INTERIOR_CUE)
        notes.append("Return [[x1,y1],[x2,y2],...] in 0-1000 units.")
    if plan.output == "normalized" and plan.task == "point":
        if point_enumeration.requests_motion_direction(request.question):
            notes.append(point_enumeration.DIRECTION_CUE)
        notes.append("Return [x,y] as a JSON array in 0-1000 units.")
    if plan.array_contract is not None and plan.output != "normalized":
        notes.append(training_prompt(plan.task, plan.array_contract.many, request.question))
    elif plan.output in ("labeled_one", "labeled_many"):
        notes.append(labeled_prompt(plan.task, plan.output))
    return "\n".join(notes)


def vision_body(request, plan, frames, model, history, *, prompt=None):
    parts = []
    for frame in frames:
        image = frame["png"]
        mime = "image/png" if image.startswith(b"\x89PNG") else "image/jpeg"
        encoded = base64.b64encode(image).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
    parts.append({"type": "text", "text": prompt if prompt is not None else visual_prompt(request, plan, frames)})
    messages = []
    for q, a in history:
        messages.extend([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    messages.append({"role": "user", "content": parts})
    recording = request.input_mode == "offline" and request.recording is not None
    body = dict(
        model=model,
        messages=messages,
        max_tokens=ANSWER_TOKENS if recording or plan.output in ("labeled_many", "normalized_many") else 256,
        temperature=0,
    )
    if not (request.input_mode == "offline" and request.recording is None and len(request.frames) == 1):
        body["mm_processor_kwargs"] = {"max_pixels": min(request.max_pixels, 331776)}
    return body


def visual_result(request, plan, text, frames):
    status = "ok"
    fields = dict(evidence_scope=plan.scope)
    if frames:
        fields.update(
            source_frame_indices=[f["frame_index"] for f in frames],
            source_window_s=[frames[0]["pts"], frames[-1]["pts"]],
        )
    # The requested representation also applies when the planner leaves the prompt unchanged.
    question = request.question.casefold()
    array_requested = any(word in question for word in ("\u6570\u7ec4", "array", "["))
    explicit_vector = array_requested and (
        (plan.task in ("point", "box") and re.search(r"0\s*(?:[-–~\u81f3\u5230]|to|\.\.)\s*1000", question))
        or (plan.task == "time" and re.search(r"\bseconds?\b|\u79d2", question))
    )
    unclear = text.strip().casefold().rstrip("\u3002.")
    if unclear in (
        UNCLEAR.casefold(),
        "?",
        "\u65e0\u6cd5\u786e\u5b9a",
        "\u770b\u4e0d\u6e05",
        "\u65e0\u6cd5\u5224\u65ad",
        "cannot determine",
        "unclear",
    ):
        status = "insufficient_evidence"
    elif plan.output == "normalized_many" and plan.task == "point":
        try:
            entries, extra = read_labeled(text, "point", plan.output, array_only=True)
            points = [entry["point_2d"] for entry in entries]
            text = json.dumps(points, separators=(",", ":"))
            fields.update(extra, points_1000=points)
        except ValueError:
            status = "invalid_visual_format"
    elif plan.output in ("labeled_one", "labeled_many"):
        try:
            value, extra = read_labeled(text, plan.task, plan.output, array_only=plan.array_contract is not None)
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            fields.update(extra)
        except ValueError:
            status = "invalid_visual_format"
    elif plan.output in ("seconds", "normalized") or (plan.output == "plain" and explicit_vector):
        try:
            vector = json.loads(text)
            if isinstance(vector, dict):
                key = {"point": "point_2d", "box": "bbox_2d", "time": "event_window_s"}[plan.task]
                vector = vector[key]
            if plan.task == "time":
                if (
                    not isinstance(vector, list)
                    or len(vector) != 2
                    or not all(type(n) in (float, int) and 0 <= n <= request.asked_at for n in vector)
                    or vector[0] > vector[1]
                ):
                    raise ValueError("invalid interval")
                fields["event_window_s"] = vector
            elif plan.array_contract and (vector is None or vector == []):
                fields["grounding_matches"] = []
            else:
                (vector,) = canonical_vectors([vector], plan.task)
                fields[plan.task + "_1000"] = vector
                if plan.array_contract:
                    name = "bbox_2d" if plan.task == "box" else "point_2d"
                    fields["grounding_matches"] = [{name: vector}]
            text = json.dumps(vector, separators=(",", ":"))
        except (ValueError, KeyError):
            status = "invalid_visual_format"
    elif plan.task == "count" and re.fullmatch(r"[0-9]{1,12}", text):
        fields["count"] = int(text)
    if status != "ok":
        text = failure(request, status).text
    return OfflineResult(text, status, task="offline_" + plan.task + "_v1", fields=fields)


async def complete(client, url, body, headers=None):
    response = await client.post(url, json=body, headers=headers)
    return completion_text(response)


def completion_text(response):
    response.raise_for_status()
    choice = response.json()["choices"][0]
    return choice_text(choice)


def choice_text(choice):
    text = choice["message"]["content"]
    if choice.get("finish_reason") != "stop" or not isinstance(text, str) or not text.strip():
        raise ValueError("incomplete completion")
    return text.strip()


def visual_response(request, plan, response, frames):
    """Keep point-generation diagnostics alongside the existing business status."""
    if plan.task != "point":
        return visual_result(request, plan, completion_text(response), frames)
    response.raise_for_status()
    payload = response.json()
    choice = payload["choices"][0]
    reason = choice.get("finish_reason")
    try:
        text = choice_text(choice)
    except ValueError:
        result = failure(request, "invalid_visual_format")
        issue = {"length": "output_token_limit", "stop": "empty_response"}.get(reason, "incomplete_completion")
    else:
        result = visual_result(request, plan, text, frames)
        issue = None
        if result.status == "invalid_visual_format":
            try:
                json.loads(text)
            except ValueError:
                issue = "invalid_json"
            else:
                issue = "invalid_coordinates"
    result.fields["ov_finish_reason"] = reason
    usage = payload.get("usage") or {}
    if "completion_tokens" in usage:
        result.fields["ov_completion_tokens"] = usage["completion_tokens"]
    if issue:
        result.fields["visual_format_error"] = issue
    return result


CURRENT_LOOKBACK_S = 4.0
MAX_IMAGES = 8


class Subtask:
    def __init__(self, client_factory=httpx.AsyncClient):
        self.vision_url = ""
        self.ffprobe = "ffprobe"
        self.vision_model = "ov25-4b-instruct"
        self.planner_url = ""
        self.planner_model = ""
        self.key = None
        self.planner_timeout = 3.0
        self.chat_settings = None
        self.client_factory = client_factory
        self.options = Offline()

    async def ask_planner(self, client, body):
        # None disables the planner. An empty key is valid for an explicitly
        # configured local planner that doesn't require authorization.
        if self.key is None:
            raise ValueError("planner disabled")
        headers = {"Authorization": "Bearer " + self.key} if self.key else None
        async with asyncio.timeout(self.planner_timeout):
            return await complete(client, self.planner_url, body, headers)

    async def plan(self, client, request, history):
        if self.key is None:
            raise ValueError("planner not configured")
        data = dict(
            question=request.question,
            dialogue=history,
            input_mode=request.input_mode,
            route=request.route,
            asked_at=request.asked_at,
            has_current_frame=request.current_frame is not None,
            visible_end=(
                min(request.asked_at, request.recording.end) if request.recording is not None else request.asked_at
            ),
        )
        recorded = request.input_mode == "offline"
        if request.input_mode == "offline":
            stem, choices = rewrite.choice_parts(request.question)
            if choices:
                data.update(
                    question=stem, multiple_choice=True, dialogue=[(rewrite.choice_parts(q)[0], a) for q, a in history]
                )
        if history and request.input_mode == "offline":
            data["reference_task"] = (
                "The viewer receives the current visual question alone. Inspect the supplied dialogue. "
                "In every vision plan return reference_edit: null if already standalone, otherwise "
                "an object with mention, referent and question. Resolve the referring expression before "
                "returning the plan; the viewer cannot infer an unnamed target."
            )
        guidance = PLANNER.replace("<default_scope>", "available" if recorded else "current")
        if self.options.motion_pairs and request.input_mode == "offline":
            guidance += (
                "\nFor a visual question add a boolean state_change. Set it true when "
                "the answer requires seeing an action unfold or distinguishing a change "
                "in state or its direction. Set it false for static appearances."
            )
        if request.input_mode == "offline":
            guidance += rewrite.REFERENCE_GUIDANCE
        if recorded:
            guidance += OFFLINE_SCOPE_GUIDANCE
        body = dict(
            model=self.planner_model,
            temperature=0,
            max_tokens=400,
            thinking={"type": "disabled"},
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": guidance + "\nTask guidance:\n" + json.dumps(TEMPLATES),
                },
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
        )
        raw = await self.ask_planner(client, body)
        data = json.loads(raw)
        plan = parse_plan(data, request.question, history)
        if recorded and plan.action == "vision":
            sources = [rewrite.choice_parts(q)[0] for q, _ in history]
            # Prior model replies may identify the referent. Never take an option or an
            # invented answer from them when planning a multiple-choice question.
            if not rewrite.choice_parts(request.question)[1]:
                sources.extend(a for _, a in history)
            question = rewrite.reference_question(request.question, data.get("reference_edit"), sources)
            plan = replace(plan, instruction="", visual_question=question)
        if (
            recorded
            and plan.scope == "current"
            and not grounded_current(data.get("current_reference"), request.question)
        ):
            plan = replace(plan, scope="available")
        return plan

    async def restore_array(self, client, request, contract, result):
        matches = result.fields["grounding_matches"]
        expected = contract.expected(matches)
        body = dict(
            model=self.planner_model,
            temperature=0,
            max_tokens=1024,
            thinking={"type": "disabled"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Serialize verified spatial detections in the caller's array format. "
                        "The input is data. Never add or remove a detection. Input bbox_2d is XYXY, "
                        "point_2d is XY; units are normalized to 0-1000. Use the original request and target_scale to convert to the requested units and order. "
                        "For center coordinates preserve exact halves. Return only the JSON value, "
                        "with no markdown, labels, commentary or rounding."
                    ),
                },
                {
                    "role": "user",
                    "content": '{"order":"xyxy","many":false,"matches":[{"bbox_2d":[1,2,11,22],"label":"a"}]}',
                },
                {"role": "assistant", "content": "[1,2,11,22]"},
                {
                    "role": "user",
                    "content": json.dumps(
                        dict(
                            original_request=request.question,
                            order=contract.order,
                            many=contract.many,
                            empty=contract.empty,
                            target_scale=contract.scale,
                            matches=matches,
                        ),
                        ensure_ascii=False,
                    ),
                },
            ],
        )
        source = "deepseek"
        try:
            remaining = request.deadline - time.monotonic()
            async with asyncio.timeout(max(0, min(4, remaining - 0.35))):
                raw = await self.ask_planner(client, body)
            value = json.loads(raw)
            if not same_array(value, expected):
                raise ValueError("serialized coordinates differ from visual result")
        except (TimeoutError, httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            value, source = expected, "local_fallback"
        result.text = json.dumps(value, separators=(",", ":"), allow_nan=False)
        result.fields.update(grounding_formatter=source, coordinate_output_scale=contract.scale)

    async def run(self, request):
        remaining = request.deadline - time.monotonic() - 0.15
        if remaining <= 0:
            return failure(request, "request_timeout")
        try:
            async with (
                asyncio.timeout(remaining),
                self.client_factory(trust_env=False, timeout=None) as client,
            ):
                result = await self.answer(client, request)
                if not rewrite.check_answer(request.question, result):
                    return failure(request, "invalid_visual_format")
                return result
        except VideoBudgetError:
            return failure(request, "input_budget_exceeded")
        except TimeoutError:
            return failure(request, "request_timeout")
        except (httpx.HTTPError, OSError):
            return failure(request, "upstream_unavailable")

    async def send_video(self, client, url, model, path, question, history, **kwargs):
        return await budgeted_video(
            client,
            url,
            model,
            path,
            question,
            history,
            chat=self.chat_settings,
            options=self.options,
            ffprobe=self.ffprobe,
            **kwargs,
        )

    async def direct_after_empty(self, client, request, source, scope, *, reason="empty_localization"):
        try:
            response = await self.send_video(
                client, self.vision_url, self.vision_model, source, request.question, brief_history(request.dialogue),
                max_tokens=ANSWER_TOKENS,
            )
            result = visual_result(request, Plan("vision"), completion_text(response), [])
        except (ValueError, KeyError, IndexError, TypeError):
            result = failure(request, "invalid_visual_format")
        except httpx.HTTPError:
            result = failure(request, "upstream_unavailable")
        result.fields.update(
            selection_route="native_video_fallback",
            fallback_reason=reason,
            window_source="visible_scope",
            selected_window_s=list(scope),
            target_window_s=list(scope),
            supplied_window_s=list(scope),
            answer_input="video_url",
        )
        return result

    async def answer_current_clip(self, client, request, plan, history, *, observation="", motion_sampling=False):
        recording = request.recording
        end = min(request.asked_at, recording.end)
        start = max(0.0, end - CURRENT_LOOKBACK_S)
        contract = plan.array_contract
        visual_request, visual_plan = request, plan
        if contract is not None:
            visual_request = replace(request, question=contract.question)
            visual_plan = array_visual_plan(plan)
            history = []
        with TemporaryDirectory() as directory:
            source = recording.path
            if start > 0 or end < recording.end:
                source = Path(directory) / "current.mp4"
                try:
                    start, end = await cut_video(recording, start, end, source)
                except (ValueError, OSError):
                    return failure(request, "insufficient_evidence")
            prompt = "The playback cursor is at the END of this clip. Use earlier frames as context.\n" + visual_prompt(
                visual_request, visual_plan, []
            )
            if plan.task == "time":
                prompt += f"\nUse the original recording timeline: this clip spans {start:.6f} to {end:.6f} seconds."
            response = await self.send_video(
                client,
                self.vision_url,
                self.vision_model,
                source,
                prompt,
                history,
                max_tokens=ANSWER_TOKENS,
                **({"observation": observation} if observation else {}),
                **({"motion_frame_limit": len(recording.indices(start, end, 32))} if motion_sampling else {}),
            )
            try:
                result = visual_response(visual_request, visual_plan, response, [])
            except (ValueError, KeyError, TypeError, IndexError):
                result = failure(request, "invalid_visual_format")
        if motion_sampling:
            result.fields.update(
                video_frame_budget=response.extensions.get("ov_video_frames"),
                native_frame_budget=response.extensions.get("ov_native_frame_budget"),
                video_max_pixels=response.extensions.get("ov_video_max_pixels"),
            )
        result.fields["viewing_instruction"] = response.extensions.get("ov_observation", "")
        span = result.fields.get("event_window_s")
        if span and not start <= span[0] <= span[1] <= end:
            result = failure(request, "invalid_visual_format")
        if contract is not None and result.status == "ok":
            await self.restore_array(client, request, contract, result)
        result.fields.update(
            selection_route="current_clip",
            answer_input="video_url",
            target_window_s=[start, end],
            ov_capabilities=[plan.task],
        )
        return result

    async def answer_video_clip(
        self, client, request, plan, history, *, observation="", reference=None, motion_sampling=False
    ):
        recording = request.recording
        end = min(request.asked_at, recording.end)
        start = 0.0
        if plan.scope == "range":
            start, requested_end = plan.times
            end = min(end, requested_end)
        elif plan.scope == "last":
            start = max(0.0, end - plan.times[0])
        trace = dict(selection_route="native_clip", ov_capabilities=[])
        if start > end:
            return failure(request, "insufficient_evidence")
        question = request.question
        try:
            with TemporaryDirectory() as directory:
                source = recording.path
                if start > 0 or end < recording.end:
                    source = Path(directory) / "visible.mp4"
                    start, end = await cut_video(recording, start, end, source)
                if reference:
                    trace.update(
                        locator_input="native_video", locator_supplied_window_s=[start, end], ov_capabilities=["time"]
                    )
                    scope = [start, end]
                    prompt = location_prompt(reference["anchor"], end - start)
                    trace.update(
                        reference_event=reference["anchor"],
                        requested_detail=reference["target"],
                        clip_relation=reference["relation"],
                    )
                    selection = await locate(
                        client, self, source, prompt, scope, completion_text, fps=getattr(recording, "fps", None)
                    )
                    trace.update(selection)
                    reason = selection.get("fallback_reason")
                    if not reason:
                        target = selection["selected_window_s"]
                        padded = viewing_window(target, scope, reference["relation"])
                        if padded is None:
                            reason = "no_adjacent_footage"
                    if not reason:
                        clip = Path(directory) / "target.mp4"
                        trace.update(predicted_target_window_s=target, padded_window_s=padded)
                        try:
                            trace["target_window_s"] = await cut_video(recording, *padded, clip)
                        except ValueError:
                            reason = "clip_unavailable"
                    if reason:
                        result = await self.direct_after_empty(client, request, source, scope, reason=reason)
                        trace.update(result.fields)
                        trace["ov_capabilities"] = ["time", "qa"]
                        result.fields.update(trace)
                        return result
                    source = clip
                else:
                    trace["target_window_s"] = [start, end]
                trace["answer_input"] = "video_url"
                trace["ov_capabilities"].append(plan.task)
                extra = {"observation": observation} if observation else {}
                if motion_sampling:
                    extra["motion_frame_limit"] = len(recording.indices(*trace["target_window_s"], 32))
                response = await self.send_video(
                    client, self.vision_url, self.vision_model, source, question, history, max_tokens=ANSWER_TOKENS, **extra
                )
                if "ov_video_frames" in response.extensions:
                    trace["video_frame_budget"] = response.extensions["ov_video_frames"]
                    trace["native_frame_budget"] = response.extensions.get("ov_native_frame_budget")
                    trace["video_max_pixels"] = response.extensions.get("ov_video_max_pixels")
                    trace["viewing_instruction"] = response.extensions["ov_observation"]
                result = visual_response(request, plan, response, [])
        except (ValueError, TypeError, KeyError, IndexError):
            result = failure(request, "invalid_visual_format" if "answer_input" in trace else "insufficient_evidence")
        result.fields.update(trace)
        return result

    async def answer(self, client, request, *, prepared_plan=None):
        history = brief_history(request.dialogue)
        live = request.input_mode == "live"
        cap = 4.0 if live else 8.0
        remaining = request.deadline - time.monotonic() - 0.15
        fallback = False
        try:
            async with asyncio.timeout(min(cap, max(0.0, remaining * 0.45))):
                plan = prepared_plan if prepared_plan is not None else await self.plan(client, request, history)
        except (
            TimeoutError,
            httpx.HTTPError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ):
            if live and request.route == "chat":
                return failure(request, "upstream_unavailable")
            fallback = True
            plan = Plan("vision", scope="current" if live else "available")
        if not live:
            stem, choices = rewrite.choice_parts(request.question)
            if choices and plan.action == "text":
                plan = Plan("vision")
            interval = rewrite.seconds_range(stem)
            if interval is not None and plan.action != "clarify":
                if interval[1] < interval[0]:
                    return failure(request, "clarification")
                plan = replace(plan, action="vision", scope="range", times=interval)
            elif fallback:
                plan = self.offline_fallback(request)
                if plan is None:
                    return failure(request, "clarification")
        if plan.action in ("text", "clarify"):
            return OfflineResult(
                plan.instruction,
                "clarification" if plan.action == "clarify" else "ok",
                task="offline_" + plan.action + "_v1",
            )
        original_question = request.question
        if plan.visual_question is not None and not plan.array_contract:
            if plan.visual_question != request.question:
                history = []
            request = replace(request, question=plan.visual_question)
        if not live and request.recording is not None and plan.scope == "current":
            return await self.answer_current_clip(client, request, plan, history)
        trace = {}
        temporal_scope = not live and request.recording is not None and plan.scope in ("available", "range", "last")
        if temporal_scope and plan.output == "plain" and plan.task in rewrite.VIDEO_TASKS:
            prompt, changed = rewrite.prepare(request.question, plan.instruction, history)
            result = await self.answer_video_clip(client, replace(request, question=prompt), plan, history)
            result.fields.update(
                selection_route="video_qa",
                prompt_rewritten=changed,
                viewing_instruction=plan.instruction if changed else "",
                planner_fallback=fallback,
            )
            return result
        full_scope = temporal_scope and plan.scope == "available" and request.asked_at >= request.recording.end
        if full_scope and plan.task == "time":
            question = original_question
            try:
                response = await temporal_video(
                    client,
                    self.vision_url,
                    self.vision_model,
                    request.recording,
                    question,
                    history,
                    max_tokens=ANSWER_TOKENS,
                    chat=self.chat_settings,
                    options=self.options,
                    ffprobe=self.ffprobe,
                )
                trace["tg_sampling"] = response.extensions["tg_sampling"]
                text = completion_text(response)
            except (ValueError, KeyError, IndexError, TypeError):
                return failure(request, "invalid_visual_format")
            result = visual_result(
                replace(request, asked_at=request.recording.end), replace(plan, scope="available"), text, []
            )
            result.fields.update(
                trace,
                ov_capabilities=[plan.task],
                selection_route="native_video",
                supplied_window_s=[0.0, request.recording.end],
            )
            if fallback:
                result.fields["planner_fallback"] = True
            return result
        try:
            frames = await select_frames(request, plan, self.options.motion_pairs)
        except (ValueError, OSError, RuntimeError):
            return failure(request, "insufficient_evidence")
        if not frames:
            return failure(request, "insufficient_evidence")
        visual_request, visual_plan, visual_history = request, plan, history
        contract = plan.array_contract
        if contract is not None:
            # The planner already resolved references. Keep caller schemas in prior turns
            # out of OV's message, as they can override the training-format instruction.
            visual_request = replace(request, question=contract.question)
            visual_plan = array_visual_plan(plan)
            visual_history = []
        prompt = None
        if (
            self.options.reference_points
            and not live
            and request.recording is None
            and len(frames) == 1
            and contract is None
            and visual_plan.task == "point"
            and visual_plan.output in ("normalized", "normalized_many")
        ):
            question = reference_point.observation(visual_request.question)
            if question != visual_request.question:
                prompt = visual_prompt(visual_request, visual_plan, frames, question=question)
                trace["question_rewrite"] = "reference_point"
        body = vision_body(visual_request, visual_plan, frames, self.vision_model, visual_history, prompt=prompt)
        try:
            if (
                visual_plan.task == "point"
                and visual_plan.output in ("normalized", "normalized_many")
                and contract is None
            ):
                response = await client.post(self.vision_url, json=body)
                result = visual_response(visual_request, visual_plan, response, frames)
            else:
                text = await complete(client, self.vision_url, body)
                result = visual_result(visual_request, visual_plan, text, frames)
        except (ValueError, KeyError, IndexError, TypeError):
            return failure(request, "invalid_visual_format")
        if contract is not None and result.status == "ok":
            await self.restore_array(client, request, contract, result)
        trace["ov_capabilities"] = [plan.task]
        result.fields.update(trace)
        if fallback:
            result.fields["planner_fallback"] = True
        return result
