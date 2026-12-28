"""Duration-based OV2.5 codec QA on the visible part of an offline recording."""

import asyncio
from bisect import bisect_right
from contextlib import suppress
import json
import logging
import os
from pathlib import Path
import re
import signal
import sys
from tempfile import TemporaryDirectory

from .config import CodecOverrides
from .offline.clips import cut_video
from .subtask import DirectSubtask, OfflineResult

_LOG = logging.getLogger(__name__)
LONG_VIDEO_THRESHOLD_S = 1800


def profile(seconds, size):
    """Target canvases and maximum pixels per canvas. See docs/codec.md for the comparison."""
    if size not in ("2b", "4b", "9b"):
        raise ValueError("unknown OV2.5 codec profile")
    if seconds <= 30:
        return (128 if size == "9b" else 64), 313600
    if seconds <= 120:
        return 256, 313600
    if seconds <= LONG_VIDEO_THRESHOLD_S:
        return 512, 313600
    return (768, 235200) if size == "9b" else (1024, 156800)


def plan(seconds, size, settings, overrides=None):
    """Resolve each option separately. Only derive the sample count after resolving TC."""
    tc, mp = profile(seconds, size)
    manual = settings.model_dump(include=set(CodecOverrides.model_fields), exclude_none=True)
    if overrides is not None:
        manual.update(overrides.model_dump(exclude_none=True))
    tc = manual.get("tc", tc)
    return dict(
        strategy="adaptive_pwindow", target_canvas=tc, max_pixels=manual.get("mp", mp),
        num_sampled_frames=manual.get("num_sampled_frames", 8 * tc), patch=16, block_size=3,
        canvas_format="jpg",
        options=dict(
            # Decoder processes follow the visible duration, independently of canvas grouping.
            parallel_segments=manual.get("parallel_segments", 4 if seconds <= LONG_VIDEO_THRESHOLD_S else 8),
            threads_per_segment=1,
            max_dim=616, group_size=32, images_per_group=4, frame_sampling_mode="uniform_count",
            bitcost_grid="sub", pwindow_segments=0, pwindow_windows=3, pwindow_min_groups=12,
            pwindow_max_groups=45, pwindow_order="anchor_first", pwindow_window_mode="uniform",
            pwindow_anchor_policy="start", pwindow_fill_canvas=True, pwindow_compress_filler_timestamps=False,
            adaptive_pwindow_min_windows=0, adaptive_pwindow_max_windows=7,
            adaptive_pwindow_allocation_power=manual.get("allocation_power", 1.0),
        ),
    )


class Worker:
    """One lazy, serialized model process. Cancellation stops the active job and its decoders."""

    def __init__(self, settings):
        self.settings = settings
        self.directory = str(Path(settings.model_path).absolute())
        self.lock = asyncio.Lock()
        self.process = None

    async def infer(self, *, path, question, config):
        async with self.lock:
            try:
                if self.process is None or self.process.returncode is not None:
                    # -P keeps the neighbouring locale.py from shadowing Python's standard library.
                    self.process = await asyncio.create_subprocess_exec(
                        self.settings.python or sys.executable, "-P", str(Path(__file__).with_name("codec_worker.py")),
                        self.directory, env=self.settings.worker_environment(),
                        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, start_new_session=True,
                    )
                message = dict(path=str(path), question=question, config=config,
                               context_tokens=self.settings.context_tokens, encoder_tokens=self.settings.encoder_tokens)
                self.process.stdin.write(json.dumps(message).encode() + b"\n")
                await self.process.stdin.drain()
                return json.loads(await self.process.stdout.readline())
            except (Exception, asyncio.CancelledError):
                await self.close()
                raise

    async def close(self):
        proc, self.process = self.process, None
        if proc is not None:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()


class CodecSubtask:
    accepts_codec = True

    def __init__(self, host):
        self.host = host
        self.settings = settings = host.settings.codec
        if not settings.model_path or not Path(settings.model_path).is_dir():
            raise ValueError("codec.model_path must name a trusted local OV2.5 model directory")
        name = Path(settings.model_path).name
        match = re.search(r"(?:^|[-_])([249]b)(?:[-_]|$)", name.casefold())
        self.size = settings.model_size or (match and match[1])
        if not self.size:
            raise ValueError("set codec.model_size for a model directory without a size in its name")
        self.worker = Worker(settings)

    async def aclose(self):
        await self.worker.close()

    async def run(self, request):
        if request.input_mode != "offline":
            return await DirectSubtask(self.host).run(request)
        language = self.host.locale.pick(request.question)
        video = request.recording
        count = bisect_right(video.timestamps, request.asked_at)
        if count < 2:
            return OfflineResult(self.host.say(language, "no_usable_frames"), "insufficient_evidence")
        # Recording.inspect checks CFR. Count the last visible frame's duration as well.
        seconds = count / video.fps
        cfg = plan(seconds, self.size, self.settings, request.codec)
        details = dict(model_size=self.size, seconds=seconds, tc=cfg["target_canvas"], mp=cfg["max_pixels"],
                       num_sampled_frames=cfg["num_sampled_frames"],
                       parallel_segments=cfg["options"]["parallel_segments"],
                       allocation_power=cfg["options"]["adaptive_pwindow_allocation_power"])
        fields = dict(backend="ov25_codec", codec=details, source_window_s=[0., video.timestamps[count - 1]])
        with TemporaryDirectory(dir=video.path.parent) as directory:
            path = video.path
            if count < len(video.timestamps):
                path = Path(directory) / "visible.mp4"
                await cut_video(video, 0., request.asked_at, path)
            cfg["cache_root"] = directory
            try:
                answer = await self.worker.infer(path=path, question=request.question, config=cfg)
            except Exception as exc:
                _LOG.warning("codec worker failed: %s", type(exc).__name__)
                return OfflineResult(self.host.say(language, "offline_model_no_answer"), "upstream_unavailable",
                                     "offline_codec", fields)
        text = answer.pop("text", "").strip()
        fields["finish_reason"] = answer.pop("finish_reason", None)
        details.update(answer)
        if "limit" in details:
            text = self.host.say(language, "codec_over_budget", **details)
            return OfflineResult(text, "codec_over_budget", "offline_codec", fields)
        if not text:
            return OfflineResult(self.host.say(language, "no_usable_answer"), "invalid_visual_format",
                                 "offline_codec", fields)
        return OfflineResult(text, task="offline_codec", fields=fields)


def factory(host):
    return CodecSubtask(host)
