"""ReplyGenerator — Handles all reply/comment generation logic.

Extracted from Brain to isolate reply-specific concerns:
- Relevance classification (should we reply to this comment?)
- Reply text generation with platform-specific templates
- Spanish translation for Telegram previews

This class has no dependency on memory_service — it only needs
a PromptRenderer for templating, and an LM `call_lm` callable.
"""
from __future__ import annotations
import re as _re
from typing import Awaitable, Callable

from config.platform import get_limit
from core.prompt_renderer import PromptRenderer
from core.text_sanitizer import strip_hashtags, truncate_to


class ReplyGenerator:
    """Generates replies to comments and translates text for Telegram previews.

    Constructor parameters:
        renderer: PromptRenderer (owns Jinja env + configured system template)
        call_lm: Async callable that sends a system+user prompt to LMStudio
                 Signature: Callable[[str, str], Awaitable[str]]
    """

    def __init__(self, renderer: "PromptRenderer", call_lm: Callable[[str, str], Awaitable[str]]) -> None:  # type: ignore[valid-type]
        self.renderer = renderer
        self.call_lm = call_lm

    async def translate_es(self, text: str) -> str:
        """Return a Spanish translation of `text` for Telegram preview."""
        stripped = _re.sub(r"https?://\S+", "", text).strip()
        system = (
            "Translate the following text into natural, fluent Spanish. "
            "Restructure sentences to follow Spanish syntax — do not translate word-for-word. "
            "Keep English tech terms as-is (e.g. JavaScript, Rust, quota, server, pipeline, deploy, PR, CI/CD). "
            "Preserve ALL hashtags exactly as written, never translate them. "
            "Use correct Spanish punctuation (¿ and ¡ where needed). "
            "Output only the translation, nothing else."
        )
        raw = await self.call_lm(system, stripped)
        return raw.strip()

    async def evaluate_relevance(self, comment_content: str, post_text: str) -> bool:
        """Return True if the LM judges the comment worth replying to."""
        system = (
            "You are a binary relevance classifier. "
            "Output exactly one word: YES or NO. No punctuation, no explanation."
        )
        user_text = self.renderer.render_relevance_check(
            post_text=post_text, comment_content=comment_content
        )
        result = await self.call_lm(system, user_text)
        return result.strip().upper().startswith("YES")

    async def generate_reply(
        self, comment_content: str, post_text: str, platform: str
    ) -> str:
        """Generate a reply. Uses the profile's configured system template + {platform}_reply.j2."""
        system_text, user_text = self.renderer.render_reply(
            platform=platform, post_text=post_text, comment_content=comment_content
        )
        limit = get_limit(platform)
        raw = await self.call_lm(system_text, user_text)
        return truncate_to(strip_hashtags(raw), limit)
