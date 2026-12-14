"""Send a complete caller-provided recording to OV's native video interface."""

import asyncio
import base64
from contextlib import suppress
from fractions import Fraction
import json
import math
import os
from time import perf_counter
from uuid import uuid4

from .tg_sampling import BLOCK, content_frames, resized, temporal_plan


async def post_video(
    client,
    url,
    model,
    path,
    question,
    history,
    *,
    max_tokens=220,
    num_frames=None,
    max_pixels=None,
    fps=None,
    sampled=None,
):
    # Keep memory bounded for large recordings. Each non-final chunk contains
    # whole base64 triplets, so their encodings concatenate without padding.
    marker = uuid4().hex
    mime = "video/quicktime" if path.suffix.lower() == ".mov" else "video/mp4"
    messages = []
    for q, a in history:
        messages.extend([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": f"data:{mime};base64,{marker}"}},
                {"type": "text", "text": question},
            ],
        }
    )
    payload = dict(
        model=model,
        messages=messages,
        temperature=0,
        max_tokens=max_tokens,
        chat_template_kwargs={"enable_thinking": False},
    )
    if max_pixels is not None:
        payload["mm_processor_kwargs"] = {"max_pixels": max_pixels}
    if num_frames is not None:
        payload["media_io_kwargs"] = {"video": {"num_frames": num_frames}}
        if fps is not None:
            payload["media_io_kwargs"]["video"]["fps"] = fps
    if sampled is not None:
        indices, images, count = sampled
        payload["media_io_kwargs"]["video"].update(
            frames_indices=indices, total_num_frames=count, duration=count / fps, do_sample_frames=False
        )
        messages[-1]["content"][0]["video_url"]["url"] = "data:video/jpeg;base64," + ",".join(
            base64.b64encode(image).decode("ascii") for image in images
        )
        return await client.post(url, json=payload)
    prefix, suffix = json.dumps(payload).encode().split(marker.encode())
    with path.open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        length = len(prefix) + 4 * ((size + 2) // 3) + len(suffix)

        async def content():
            yield prefix
            while chunk := await asyncio.to_thread(source.read, 3 * 256 * 1024):
                yield base64.b64encode(chunk)
            yield suffix

        return await client.post(
            url,
            content=content(),
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(length),
            },
        )


class VideoBudgetError(Exception):
    """No room for a video in the current request."""


async def video_stream(path, entries, ffprobe="ffprobe"):
    proc = await asyncio.create_subprocess_exec(
        ffprobe,
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-f",
        "mov",
        "-select_streams",
        "V:0",
        "-show_entries",
        f"stream={entries}",
        "-of",
        "json",
        str(path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        raw, _ = await proc.communicate()
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
    try:
        (stream,) = json.loads(raw)["streams"]
    except (ValueError, KeyError, TypeError):
        return None
    return stream if isinstance(stream, dict) else None


async def video_dimensions(path, ffprobe="ffprobe"):
    stream = await video_stream(path, "width,height", ffprobe)
    if stream is None:
        return None
    try:
        w, h = int(stream["width"]), int(stream["height"])
        if min(w, h) < 1:
            raise ValueError("invalid dimensions")
    except (ValueError, KeyError, TypeError):
        return None
    return w, h


async def frame_token_bound(path, ffprobe="ffprobe"):
    dimensions = await video_dimensions(path, ffprobe)
    if dimensions is None:
        # Largest geometry admitted by the gateway. Keep the budget conservative.
        return 9000
    w, h = dimensions
    # Checkpoint uses 16-pixel patches with 3x3 spatial merging.
    return math.ceil(w / 48) * math.ceil(h / 48) + 16


def capacity_error(response):
    if response.status_code != 400:
        return False
    message = response.text.lower()
    return any(
        s in message
        for s in (
            "encoder cache size",
            "maximum context length",
            "max_model_len",
            "maximum model length",
            "context window",
            "maximum input length",
            "maximum context size",
        )
    )


# Budget for approximately 1152x648 at 16:9. The processor retains aspect ratio.
MOTION_PIXELS = 746496
DEFAULT_CONTEXT_TOKENS = 12288
DEFAULT_ENCODER_TOKENS = 11552
ADAPTIVE_TOKEN_CAP = 140_000
ADAPTIVE_MIN_PIXELS = 110_592
# Counts timestamps and vision markers using the measured OV tokenizer overhead.
ADAPTIVE_TIMESTAMP_TOKENS = 11
FRAME_CONTEXT_OVERHEAD = 16
DEFAULT_VIDEO_TIERS = (
    (30, 4, 128, 258_048),
    (120, 2, 192, 313_344),
    (600, 1, 512, 258_048),
    (1800, 1, 768, 202_752),
    (3600, 1, 2048, 147_456),
    (math.inf, 1, 3072, 110_592),
)
MOTION_VIDEO_TIERS = (
    (60, 4, 256, 258_048),
    (300, 2, 512, 258_048),
    (math.inf, 1, 1024, 202_752),
)


def token_limits(question, history, max_tokens, chat=None):
    # UTF-8 byte count bounds ordinary byte-level BPE tokens. Reserve room for
    # turn delimiters, visual timestamps, model output and the generation prefix.
    text_bytes = len(question.encode()) + sum(len(x.encode()) for turn in history for x in turn)
    context_tokens = chat.context_tokens if chat else DEFAULT_CONTEXT_TOKENS
    encoder_tokens = chat.encoder_tokens if chat else DEFAULT_ENCODER_TOKENS
    if context_tokens < 1 or encoder_tokens < 1:
        raise ValueError("Video token budgets must be positive integers")
    available = context_tokens - max_tokens - text_bytes - 256 - 16 * len(history)
    if available <= 0:
        raise VideoBudgetError
    return encoder_tokens, available


def video_tier(duration, motion=False):
    tiers = MOTION_VIDEO_TIERS if motion else DEFAULT_VIDEO_TIERS
    return next(tier[1:] for tier in tiers if duration <= tier[0])


def adaptive_video_plan(stream, encoder_tokens, available, *, motion=False):
    try:
        width, height = int(stream["width"]), int(stream["height"])
        source_fps = float(Fraction(stream["avg_frame_rate"]))
        duration = float(stream["duration"])
        if min(width, height) < 1 or not 0 < source_fps <= 120 or not 0 < duration < math.inf:
            return None
        declared_frames = stream.get("nb_frames")
        count = round(duration * source_fps) if declared_frames in (None, "N/A") else int(declared_frames)
    except (TypeError, ValueError, KeyError, ZeroDivisionError, OverflowError):
        return None
    if count < 2:
        return None

    target_fps, frame_cap, target_pixels = video_tier(duration, motion)
    min_width, min_height = resized(width, height, ADAPTIVE_MIN_PIXELS)
    min_grid = (min_width // BLOCK) * (min_height // BLOCK)
    if min_grid < 1:
        return None
    frames = min(
        max(8, round(duration * target_fps)),
        frame_cap,
        count,
        encoder_tokens // min_grid,
        available // (min_grid + FRAME_CONTEXT_OVERHEAD),
        ADAPTIVE_TOKEN_CAP // (min_grid + ADAPTIVE_TIMESTAMP_TOKENS),
    )
    # The OV media loader samples on an even frame grid.
    frames -= frames % 2
    if frames < 2:
        raise VideoBudgetError

    units = min(
        encoder_tokens // frames,
        available // frames - FRAME_CONTEXT_OVERHEAD,
        ADAPTIVE_TOKEN_CAP // frames - ADAPTIVE_TIMESTAMP_TOKENS,
    )
    pixels = min(target_pixels, max(ADAPTIVE_MIN_PIXELS, units * BLOCK**2))
    scaled_width, scaled_height = resized(width, height, pixels)
    grid = (scaled_width // BLOCK) * (scaled_height // BLOCK)
    if not 0 < grid <= units:
        raise VideoBudgetError
    return frames, pixels, grid, source_fps


async def send_adaptive_video(client, url, model, path, question, history, *, plan, available, max_tokens, observation):
    frames, pixels, grid, source_fps = plan
    planned_frames = frames
    observation_room = available - frames * (grid + FRAME_CONTEXT_OVERHEAD)
    if observation and len((observation + "\n\n").encode()) > observation_room:
        observation = ""
    while True:
        prompt = observation + "\n\n" + question if observation else question
        # Source fps makes the loader's uniform sampler use num_frames as the cap.
        response = await post_video(
            client,
            url,
            model,
            path,
            prompt,
            history,
            max_tokens=max_tokens,
            num_frames=frames,
            max_pixels=pixels,
            fps=source_fps,
        )
        if not capacity_error(response):
            response.extensions.update(
                ov_native_frame_budget=planned_frames,
                ov_video_frames=frames,
                ov_video_max_pixels=pixels,
                ov_observation=observation,
                ov_adaptive_visual_tokens=frames * grid,
            )
            return response
        if observation:
            observation = ""
        elif frames == 2:
            raise VideoBudgetError
        else:
            frames = max(2, 2 * (frames // 4))


async def budgeted_video(
    client,
    url,
    model,
    path,
    question,
    history,
    *,
    max_tokens=220,
    observation="",
    motion_frame_limit=0,
    chat=None,
    options=None,
    ffprobe="ffprobe",
):
    encoder_tokens, available = token_limits(question, history, max_tokens, chat)
    if options and options.adaptive_sampling:
        stream = await video_stream(path, "width,height,avg_frame_rate,duration,nb_frames", ffprobe)
        plan = adaptive_video_plan(stream, encoder_tokens, available, motion=motion_frame_limit > 0)
        if plan is not None:
            return await send_adaptive_video(
                client,
                url,
                model,
                path,
                question,
                history,
                plan=plan,
                available=available,
                max_tokens=max_tokens,
                observation=observation,
            )
    per_frame = await frame_token_bound(path, ffprobe)
    budget = min(encoder_tokens, available)
    native_frames = min(32, budget // per_frame)
    frames = native_frames
    pixels = None
    if motion_frame_limit > native_frames and per_frame > encoder_tokens // 9:
        reduced_cost = math.ceil(MOTION_PIXELS / 48**2) + 16
        denser = min(32, motion_frame_limit, budget // reduced_cost)
        if denser > native_frames:
            pixels, frames, per_frame = MOTION_PIXELS, denser, reduced_cost
    if frames < 1:
        raise VideoBudgetError
    # Reserve the original question's visual budget first. Drop the optional
    # cue if adding text would reduce the number of frames.
    if observation and len((observation + "\n\n").encode()) > available - frames * per_frame:
        observation = ""
    while True:
        prompt = observation + "\n\n" + question if observation else question
        response = await post_video(
            client,
            url,
            model,
            path,
            prompt,
            history,
            max_tokens=max_tokens,
            num_frames=frames,
            **({"max_pixels": pixels} if pixels else {}),
        )
        if not capacity_error(response):
            response.extensions.update(ov_native_frame_budget=native_frames, ov_video_max_pixels=pixels)
            response.extensions["ov_video_frames"] = frames
            response.extensions["ov_observation"] = observation
            return response
        if observation:
            observation = ""
            continue
        if frames == 1:
            raise VideoBudgetError
        frames = max(1, frames // 2)
        if pixels is not None and frames <= native_frames:
            # A capacity retry that loses the temporal advantage should retain detail.
            pixels, frames = None, native_frames


async def temporal_video(
    client, url, model, recording, question, history, *, max_tokens=220, chat=None, options=None, ffprobe="ffprobe"
):
    started = perf_counter()
    dimensions = await video_dimensions(recording.path, ffprobe)
    if dimensions is None:
        raise OSError("Cannot determine recording dimensions")
    count = len(recording.timestamps)
    # The last presentation timestamp is the start of the final frame of this CFR stream.
    duration = count / recording.fps
    limits = token_limits(question, history, max_tokens, chat)
    plan = None
    adaptive_enabled = options and (options.adaptive_sampling if options.tg_adaptive is None else options.tg_adaptive)
    if adaptive_enabled:
        # Recording already validated the CFR source. Reuse the QA budget planner
        # without probing again or using QA's capacity retry.
        stream = dict(
            width=dimensions[0], height=dimensions[1], nb_frames=count, duration=duration, avg_frame_rate=recording.fps
        )
        adaptive = adaptive_video_plan(stream, *limits)
        if adaptive:
            frames, pixels, grid, _ = adaptive
            w, h = resized(*dimensions, pixels)
            target, cap, _ = video_tier(duration)
            plan = dict(
                strategy="adaptive_uniform",
                target_fps=target,
                frame_cap=cap,
                frames=frames,
                width=w,
                height=h,
                max_pixels=pixels,
                visual_token_budget=min(
                    limits[0],
                    limits[1] - frames * FRAME_CONTEXT_OVERHEAD,
                    ADAPTIVE_TOKEN_CAP - frames * ADAPTIVE_TIMESTAMP_TOKENS,
                ),
                planned_visual_tokens=frames * grid,
            )
    if plan is None:
        plan = temporal_plan(*dimensions, count, recording.fps, duration, *limits)
        if plan is None:
            raise VideoBudgetError
        plan["strategy"] = "legacy_uniform"
    sampled = None
    if plan["strategy"] == "adaptive_uniform" and options.tg_content:
        try:
            async with asyncio.timeout(60):
                selected = await content_frames(recording, plan)
            if selected is not None:
                indices, images, shifted = selected
                sampled = indices, images, count
                plan.update(strategy="adaptive_content", frame_indices=indices, change_frames=shifted)
            else:
                plan["fallback_reason"] = "no_change_or_dense_source"
        except (OSError, ValueError, ImportError, asyncio.IncompleteReadError, asyncio.LimitOverrunError) as exc:
            # No inference has been sent. Preserve full-video sampling on decoder failure.
            plan["fallback_reason"] = type(exc).__name__
    plan["planning_ms"] = round((perf_counter() - started) * 1000, 3)
    response = await post_video(
        client,
        url,
        model,
        recording.path,
        question,
        history,
        max_tokens=max_tokens,
        num_frames=plan["frames"],
        max_pixels=plan["max_pixels"],
        fps=recording.fps,
        sampled=sampled,
    )
    if capacity_error(response):
        raise VideoBudgetError
    response.raise_for_status()
    response.extensions["tg_sampling"] = plan
    return response
