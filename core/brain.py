from __future__ import annotations
import re
from datetime import datetime, timezone

from config.schemas import Post, RawStory, ProfileConfig
from services.memory_service import MemoryService

from core.lm_client import LMClient
from core.prompt_renderer import PromptRenderer
from core.reply_generator import ReplyGenerator
from core.text_sanitizer import (
    clean_image_prompt,
    clean_post_text,
    strip_banned_hashtags,
)
from core.weather_provider import WeatherProvider
from config.platform import get_limit
from core.utils import HASHTAG_RE, body_budget, finalize_post_text, strip_title_prefix

# Category-aware mood fallbacks for post regeneration
CATEGORY_MOOD_FALLBACKS: dict[str, str] = {
    "raw": "raw",
    "personal": "personal",
}


class Brain:
    def __init__(
        self,
        profile: ProfileConfig,
        memory_service: MemoryService,
        lmstudio_base_url: str = "http://localhost:1234",
        profile_slug: str | None = None,
        trace: bool = False,
        lm_client: LMClient | None = None,
        weather_provider: WeatherProvider | None = None,
        renderer: PromptRenderer | None = None,
    ):
        """Brain composes LMClient, WeatherProvider, PromptRenderer, ReplyGenerator.

        The composition root (AppContainer) may pass pre-built dependencies via
        `lm_client`, `weather_provider`, `renderer`. When omitted, Brain
        constructs sensible defaults from the legacy parameters
        (`lmstudio_base_url`, `profile_slug`, `trace`).
        """
        self.profile = profile
        self.memory_service = memory_service
        self.trace = trace

        self.lm_client = lm_client or LMClient(
            base_url=lmstudio_base_url,
            trace=trace,
        )
        self.weather_provider = weather_provider or WeatherProvider(
            location=profile.location,
        )

        if renderer is None:
            # profile_slug is the directory name (e.g. "alexa"), NOT profile.name ("AlexaPavlova")
            slug = profile_slug or profile.name.lower().replace(" ", "_")
            renderer = PromptRenderer(slug, system_template=profile.system_prompt_template)
        self.renderer = renderer

        self.reply_gen = ReplyGenerator(
            renderer=self.renderer,
            call_lm=self.lm_client.call,
        )

    @property
    def jinja_env(self):
        """Backward-compatible accessor — delegates to renderer."""
        return self.renderer.jinja_env

    async def aclose(self) -> None:
        """Close transports owned by this Brain. Safe to call multiple times."""
        await self.lm_client.aclose()

    # ── delegated helpers (thin Brain) ─────────────────────────────────

    async def _fetch_weather(self) -> str:
        """Delegates to WeatherProvider for testability."""
        return await self.weather_provider.fetch()

    async def _call_lm(self, system: str, user: str) -> str:
        """Delegates to LMClient for testability.

        Kept as a private method so existing tests that patch brain._call_lm
        continue to work. Now simply forwards to the injected client.
        """
        return await self.lm_client.call(system, user)

    async def generate_image_prompt(self, post_text: str, mood: str = "raw") -> str:
        """Generate image prompt keywords based on the post text and mood.

        - Regular (raw): one emotion word + dark ambient suffix (home background implied).
        - Nightlife: one emotion + one nightlife place (rave, street, club, etc.).
        """
        possessive = self.profile.pronouns.get("possessive", "their")
        if mood == "nightlife":
            image_system = (
                "You generate a two-word image prompt for a late-night portrait photo: one emotion, one nightlife place. "
                "Output exactly two lowercase words separated by a comma. No explanations. "
                "Examples: euphoric, rave | weary, sidewalk | restless, club | tender, station"
            )
            image_user = (
                f"Given this late-night {self.profile.location} post by {self.profile.name}, pick one emotion and one nightlife place:\n"
                f"{post_text}"
            )
            return clean_image_prompt(await self._call_lm(image_system, image_user))
        else:
            image_system = (
                "You generate a single lighting or atmosphere word for a selfie portrait photo. "
                "Pick one word or short phrase that describes the lighting or setting without changing the subject's appearance. "
                "Output only the word or phrase, no explanation, no punctuation. "
                "Examples: low light | lamplight | atmospheric | midnight | late night | screen glow | moody | unfiltered | quiet | intense | tired"
            )
            image_user = (
                f"Given this post by {self.profile.name}, pick one lighting/atmosphere word for {possessive} selfie photo:\n"
                f"{post_text}"
            )
            return clean_image_prompt(await self._call_lm(image_system, image_user))

    async def generate_platform_text(
        self,
        story: RawStory,
        mood: str,
        platform: str,
        scheduled_at: datetime | None = None,
        char_limit: int | None = None,
        extra_user_note: str | None = None,
    ) -> str:
        """Generate platform-specific post text for `platform` (e.g. 'mastodon', 'bluesky').

        `char_limit` is the exact character budget for the body (caller accounts for any
        URL that will be appended). Defaults to the platform limit if not provided.
        """
        limit = char_limit if char_limit is not None else get_limit(platform)

        memory_context = await self.memory_service.get_recent_titles(n=15)
        local_time_str = (scheduled_at or datetime.now(timezone.utc)).strftime(f"%Y-%m-%d %H:%M {self.profile.timezone_label}")
        weather_snippet = await self._fetch_weather()

        system_text = self.renderer.render_system(
            memory_context=memory_context,
            local_time=local_time_str,
            weather_snippet=weather_snippet,
        )
        user_text = self.renderer.render_user_post(
            mood=mood,
            profile=self.profile,
            story=story,
            local_time=local_time_str,
            weather_snippet=weather_snippet,
            memory_context=memory_context,
            char_limit=limit,
        )
        if extra_user_note:
            user_text = f"{user_text}\n\n{extra_user_note}"

        raw = clean_post_text(await self._call_lm(system_text, user_text))
        raw = strip_banned_hashtags(raw, self.profile.banned_hashtags)
        if len(raw) <= limit:
            return raw
        return await self.condense_to(raw, limit)

    async def condense_to(self, text: str, max_chars: int) -> str:
        """Condense text to fit within max_chars, preserving voice and key point.

        Hashtags are extracted deterministically before the LLM call and
        re-appended afterwards — the model has been observed mutating them
        ("#documentation_drift" → "#docu_drift") even when instructed not to.
        """
        banned_lower = {b.lower().lstrip("#") for b in self.profile.banned_hashtags}
        hashtags = [h for h in re.findall(r"#\w+", text) if h[1:].lower() not in banned_lower]
        hashtag_suffix = (" " + " ".join(hashtags)) if hashtags else ""
        body = re.sub(r"\s*#\w+", "", text)
        body = re.sub(r"[ \t]+", " ", body)
        body = re.sub(r"\n{3,}", "\n\n", body).strip()

        body_budget_val = max(max_chars - len(hashtag_suffix), 50)

        if len(body) <= body_budget_val:
            return (body + hashtag_suffix).strip()

        target = body_budget_val
        voice_note = (
            f" Voice: {self.profile.condense_voice}" if self.profile.condense_voice else ""
        )
        raw = body
        for _ in range(3):
            system = (
                f"Condense the following social media post to fit within {target} characters."
                f"{voice_note} "
                "Drop filler words or the least important detail if needed. "
                "Output only the condensed post, nothing else."
            )
            raw = clean_post_text(await self._call_lm(system, body))
            raw = re.sub(r"\s*#\w+", "", raw).strip()
            if len(raw) <= body_budget_val:
                return (raw + hashtag_suffix).strip()
            body = raw
            target = max(body_budget_val - 15, 50)
        return (raw + hashtag_suffix).strip()

    async def translate_es(self, text: str) -> str:
        """Delegates to ReplyGenerator."""
        return await self.reply_gen.translate_es(text)

    async def evaluate_relevance(self, comment_content: str, post_text: str) -> bool:
        """Delegates to ReplyGenerator."""
        return await self.reply_gen.evaluate_relevance(comment_content, post_text)

    async def generate_reply(
        self, comment_content: str, post_text: str, platform: str
    ) -> str:
        """Delegates to ReplyGenerator."""
        return await self.reply_gen.generate_reply(comment_content, post_text, platform)

    async def regenerate_text(self, post: Post, mood_templates: dict | None = None) -> tuple[str, str, str | None]:
        """Regenerate text for a queued post (used by Telegram REGEN_TEXT callback).

        Returns (mastodon_text, bluesky_text, image_prompt).

        The mood is determined from the story category with a category-aware fallback:
        raw/personal categories fall back to themselves; everything else falls back to "tech".
        """
        mood = post.raw_story.category.lower()
        if mood_templates and mood not in mood_templates:
            # Category-aware fallback: preserve raw/personal moods, default others to tech
            mood = CATEGORY_MOOD_FALLBACKS.get(mood, "tech")

        mastodon_text = strip_title_prefix(
            await self.generate_platform_text(
                post.raw_story, mood=mood, platform="mastodon",
                char_limit=body_budget(post.raw_story, "mastodon"),
            ),
            post.raw_story.title,
        )
        bluesky_text = await self.condense_to(mastodon_text, body_budget(post.raw_story, "bluesky"))

        # Strip hashtags for raw/nightlife moods
        if mood in ("raw", "nightlife"):
            mastodon_text = HASHTAG_RE.sub("", mastodon_text).strip()
            bluesky_text = HASHTAG_RE.sub("", bluesky_text).strip()

        mastodon_text = await finalize_post_text(mastodon_text, post.raw_story, "mastodon", self)
        bluesky_text = await finalize_post_text(bluesky_text, post.raw_story, "bluesky", self)

        image_prompt = (
            await self.generate_image_prompt(mastodon_text, mood=mood)
            if post.image_path else post.image_prompt
        )

        return mastodon_text, bluesky_text, image_prompt
