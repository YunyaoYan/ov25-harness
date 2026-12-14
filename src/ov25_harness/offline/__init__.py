"""Opt-in offline visual task routing for OV2.5."""

import asyncio
from contextlib import nullcontext
import logging

from ..subtask import DirectSubtask, SubtaskHost
from .gated import GatedSubtask

_LOG = logging.getLogger(__name__)


class _Transport:
    """Borrow the harness client without closing it or bypassing its OV concurrency limit."""

    def __init__(self, host, vision_url):
        self.http = host.http
        self.vision_url = vision_url
        self.slots = getattr(host.chat, "slots", None) or asyncio.Semaphore(host.settings.chat.max_concurrency)

    async def post(self, url, **kwargs):
        if url == self.vision_url:
            async with self.slots:
                return await self.http.post(url, **kwargs)
        return await self.http.post(url, **kwargs)


def factory(host: SubtaskHost):
    """Use the configured vision backend. Only [rewrite].enabled opts in to sending text."""
    chat, rewrite = host.settings.chat, host.settings.rewrite
    if chat.kind == "fake":
        return DirectSubtask(host)
    url = chat.url.rstrip("/") + "/chat/completions"
    transport = _Transport(host, url)
    plugin = GatedSubtask(client_factory=lambda **_: nullcontext(transport))
    plugin.vision_url, plugin.vision_model = url, chat.model
    plugin.chat_settings = chat
    plugin.ffprobe = host.settings.media.ffprobe
    plugin.options = host.settings.offline
    if rewrite.enabled:
        plugin.planner_url, plugin.planner_model = rewrite.url, rewrite.model
        plugin.planner_timeout = rewrite.timeout_s
        plugin.key = (rewrite.api_key() or None) if rewrite.api_key_env else ""
        if plugin.key is None:
            _LOG.warning("offline text planner disabled: %s is not set", rewrite.api_key_env)
    return plugin
