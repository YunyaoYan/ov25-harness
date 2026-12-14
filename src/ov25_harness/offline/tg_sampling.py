"""Plan whole-recording temporal grounding using the deployed OV 48-pixel token grid."""

from bisect import bisect_right
import math

BLOCK = 48
MIN_PIXELS = 3136
DEFAULT_PIXELS = 4_000_000


def resized(width, height, max_pixels):
    w, h = (round(v / BLOCK) * BLOCK for v in (width, height))
    if w * h > max_pixels:
        scale = math.sqrt(width * height / max_pixels)
        w, h = (math.floor(v / scale / BLOCK) * BLOCK for v in (width, height))
    elif w * h < MIN_PIXELS:
        scale = math.sqrt(MIN_PIXELS / (width * height))
        w, h = (math.ceil(v * scale / BLOCK) * BLOCK for v in (width, height))
    return w, h


def temporal_plan(width, height, count, fps, duration, encoder, available):
    """Match the default route's visual-token ceiling for this video and question."""
    limit = 64 if duration < 120 else 128
    native_bound = math.ceil(width / BLOCK) * math.ceil(height / BLOCK) + 16
    base_cap = min(32, min(available, encoder) // native_bound)
    if base_cap < 1 or count < 1 or fps <= 0:
        return None
    # OV's default is 1 fps, at least four frames before clipping, then even rounding.
    base_count = max(2, 2 * int(min(max(count / fps, 4), base_cap, count) // 2))
    full_w, full_h = resized(width, height, DEFAULT_PIXELS)
    budget = min(encoder, available, base_count * (full_w // BLOCK) * (full_h // BLOCK))
    grids = {}
    for units in range(2, min(budget // 2, native_bound) + 1):
        pixels = max(MIN_PIXELS, units * BLOCK**2)
        w, h = resized(width, height, pixels)
        if min(w, h) >= BLOCK:
            grids.setdefault((w // BLOCK) * (h // BLOCK), (w, h, pixels))
    sizes = sorted(grids)
    best = None
    for frames in range(2, min(limit, max(2, count)) + 1, 2):
        room = min(budget // frames, available // frames - 16)
        index = bisect_right(sizes, room) - 1
        if index < 0:
            continue
        units = sizes[index]
        spent = frames * units
        # Prefer temporal density among plans using at least 95% of the budget.
        rank = (1, frames, spent) if spent * 100 >= budget * 95 else (0, spent, frames)
        if best is None or rank > best[0]:
            best = rank, frames, units
    if best is None:
        return None
    _, frames, units = best
    w, h, pixels = grids[units]
    return dict(
        frame_cap=limit,
        frames=frames,
        width=w,
        height=h,
        max_pixels=pixels,
        visual_token_budget=budget,
        planned_visual_tokens=frames * units,
    )


def select_indices(indices, scores, frames):
    """Alternate coverage anchors and change peaks. Never borrow outside a time bin."""
    if len(indices) < frames or frames < 2 or len(scores) != len(indices):
        raise ValueError("Invalid TG candidate count")
    last = indices[-1]
    picked = [0]
    pos = 1
    shifted = 0
    for i in range(1, frames - 1):
        center = i * last / (frames - 1)
        half = last / (2 * (frames - 1))
        while pos < len(indices) and indices[pos] < center - half:
            pos += 1
        start = pos
        while pos < len(indices) and indices[pos] < center + half:
            pos += 1
        window = range(start, pos)
        anchor = min(window, key=lambda j: abs(indices[j] - center))
        best = anchor
        if i % 2:
            peak = max(window, key=lambda j: (scores[j], -abs(indices[j] - center)))
            # Ignore tiny variations in static scenes and compression noise.
            if scores[peak] > scores[anchor] + 2:
                best = peak
                shifted += 1
        picked.append(best)
    picked.append(len(indices) - 1)
    return picked, shifted


async def content_frames(recording, plan):
    """Bounded single-pass JPEG preview. Preserve original CFR indices for OV."""
    import asyncio
    from contextlib import suppress
    import io

    from PIL import Image, ImageChops, ImageStat

    count = len(recording.timestamps)
    frames = plan["frames"]
    if count < 2 * frames or frames < 4:
        return None
    stride = max(1, math.ceil((count - 1) / (4 * frames)))
    indices = list(range(0, count - 1, stride)) + [count - 1]
    width, height = plan["width"], plan["height"]
    filters = f"select='not(mod(n,{stride}))+eq(n,{count - 1})',scale={width}:{height}:flags=fast_bilinear"
    proc = await asyncio.create_subprocess_exec(
        getattr(recording, "ffmpeg", "ffmpeg"),
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "2",
        "-protocol_whitelist",
        "file",
        "-f",
        "mov",
        "-i",
        str(recording.path),
        "-map",
        "0:V:0",
        "-filter_threads",
        "1",
        "-vf",
        filters,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(len(indices)),
        "-c:v",
        "mjpeg",
        "-threads",
        "1",
        "-q:v",
        "3",
        "-f",
        "image2pipe",
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=2**20,
    )
    try:
        previous = None
        scores = []
        images = []
        size = 0
        for _ in indices:
            jpeg = await proc.stdout.readuntil(b"\xff\xd9")
            size += len(jpeg)
            if size > 96 * 1024**2:
                raise ValueError("TG preview memory budget")
            with Image.open(io.BytesIO(jpeg)) as im:
                im.draft("L", (48, 27))
                thumb = im.convert("L").resize((48, 27))
            if previous is None:
                scores.append(0.0)
            else:
                diff = ImageChops.difference(thumb, previous)
                scores.append(ImageStat.Stat(diff).rms[0])
            previous = thumb
            images.append(jpeg)
        if await proc.wait():
            raise ValueError("TG preview decode failed")
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.communicate()
    chosen, shifted = select_indices(indices, scores, frames)
    if not shifted:
        return None
    return [indices[i] for i in chosen], [images[i] for i in chosen], shifted
