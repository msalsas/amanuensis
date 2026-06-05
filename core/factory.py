from __future__ import annotations
import asyncio
import random
import uuid
from datetime import date, datetime, timedelta, timezone

from loguru import logger

from config.platform import get_limit
from config.protocols import SupportsBrain, SupportsImageGeneration, SupportsAdapter, SupportsMemoryStore
from config.schemas import RawStory, Post, ProfileConfig
from core.curator import Curator
from core.post_validator import self_critique_raw, validate_grounding
from core.scheduler import generate_schedule_times
from core.story_enricher import StoryEnricher
from core.text_sanitizer import (
    cap_hashtag_count,
    cap_opening_tic,
    enforce_hashtag_whitelist,
    repair_orphan_openers,
    strip_banned_phrases,
    strip_clock_times,
    strip_control_tokens,
    strip_meta_leaks,
    strip_persona_byline,
    strip_slot_id_leaks,
)
from core.utils import (
    HASHTAG_RE,
    body_budget,
    finalize_post_text,
    is_usable,
    strip_title_prefix,
)


def _first_sentence(text: str) -> str:
    """Return the first sentence (or first 60 chars) of `text` for tic tracking."""
    if not text:
        return ""
    for sep in (". ", "! ", "? ", "\n"):
        idx = text.find(sep)
        if idx > 0:
            return text[:idx].strip()
    return text[:60].strip()


def _apply_phrase_sanitizers(text: str, profile: ProfileConfig, recent_openers: list[str]) -> str:
    """Apply Phase 0 sanitizers that are universal across moods.

    Hashtag rules are applied separately by callers because raw/nightlife
    moods strip all hashtags downstream.
    """
    text = strip_control_tokens(text)
    text = strip_slot_id_leaks(text)
    text = strip_persona_byline(text, profile.name)
    text = strip_meta_leaks(text)
    text = repair_orphan_openers(text)
    text = strip_banned_phrases(text, profile.banned_phrases)
    text = cap_opening_tic(text, recent_openers)
    return text


def _apply_hashtag_sanitizers(text: str, profile: ProfileConfig) -> str:
    text = enforce_hashtag_whitelist(text, profile.hashtag_allowlist)
    text = cap_hashtag_count(text, max_n=2)
    return text


class BatchFactory:
    def __init__(
        self,
        profile: ProfileConfig,
        adapters: list[SupportsAdapter],
        brain: SupportsBrain,
        image_service: SupportsImageGeneration,
        memory_service: SupportsMemoryStore | None = None,
        story_enricher: StoryEnricher | None = None,
    ):
        self.profile = profile
        self.adapters = adapters
        self.brain = brain
        self.image_service = image_service
        self.memory_service = memory_service
        self.story_enricher = story_enricher
        # slot_id -> (validation_attempts, validator_skipped). Populated by
        # _validate_and_maybe_regenerate. Read by main_batch after save_post
        # to persist metrics via memory_service.record_validation.
        self.validation_metrics: dict[str, tuple[int, bool]] = {}

    async def _enrich_until(
        self,
        pool: list[RawStory],
        mood: str,
        target: int,
    ) -> list[tuple[RawStory, str]]:
        """Walk the pool, enriching one story at a time, until `target` succeed.

        Replaces the older take-top-N-then-try-enrich-all flow that lost
        every slot if the top N candidates all happened to be unfetchable
        (Mastodon SPAs, 403s, JS-heavy SPAs). With 60+ candidates and 4
        target slots, we can tolerate a high failure rate and still fill.
        """
        if self.story_enricher is None:
            return [(s, mood) for s in pool[:target]]
        out: list[tuple[RawStory, str]] = []
        for story in pool:
            if len(out) >= target:
                break
            result = await self.story_enricher.enrich(story)
            if result is None:
                logger.warning(
                    f"[enricher] dropping story '{story.title}' — trying next candidate"
                )
                continue
            out.append((result, mood))
        return out

    async def _validate_and_maybe_regenerate(
        self,
        slot_id: str,
        story: RawStory,
        mood: str,
        scheduled_at: datetime,
        mastodon_text: str,
        bluesky_text: str,
        recent_openers: list[str],
    ) -> tuple[str, str, bool, int]:
        """Run grounding/self-critique validation. On failure, regenerate once.

        Returns (mastodon_text, bluesky_text, skipped, attempts).
        skipped=True means both attempts failed and the slot should be dropped.
        """
        # Decide which validator applies. Tech/personal route to grounding
        # (regex pre-screen + LLM judge — the LLM prompt handles missing
        # body gracefully); raw routes to self-critique.
        is_grounding_mood = mood in ("tech", "personal")
        is_raw_mood = mood == "raw"
        if not (is_grounding_mood or is_raw_mood):
            self.validation_metrics[slot_id] = (0, False)
            return mastodon_text, bluesky_text, False, 0

        async def _run_validator(text: str):
            if is_grounding_mood:
                return await validate_grounding(text, story, self.brain._call_lm)
            return await self_critique_raw(text, self.brain._call_lm, story=story)

        result = await _run_validator(mastodon_text)
        if result.grounded:
            self.validation_metrics[slot_id] = (1, False)
            return mastodon_text, bluesky_text, False, 1

        logger.warning(
            f"[SLOT {slot_id}] Validator flagged claims: {[c for c, _ in result.failed_claims]}"
        )

        # Regenerate once with feedback injected into the user prompt.
        feedback = result.feedback
        try:
            regen = strip_title_prefix(
                await self.brain.generate_platform_text(
                    story, mood=mood, platform="mastodon", scheduled_at=scheduled_at,
                    char_limit=body_budget(story, "mastodon"),
                    extra_user_note=feedback,
                ),
                story.title,
            )
            regen_bluesky = await self.brain.condense_to(regen, body_budget(story, "bluesky"))
        except Exception as e:
            logger.warning(f"[SLOT {slot_id}] Regen LM call failed: {e!r} — keeping first attempt")
            self.validation_metrics[slot_id] = (2, False)
            return mastodon_text, bluesky_text, False, 2

        # Re-apply phrase sanitizers (hashtag rules will be re-applied below if mood requires)
        regen = _apply_phrase_sanitizers(regen, self.profile, recent_openers)
        regen_bluesky = _apply_phrase_sanitizers(regen_bluesky, self.profile, recent_openers)
        if mood == "nightlife":
            regen = strip_clock_times(regen)
            regen_bluesky = strip_clock_times(regen_bluesky)
        if mood not in ("raw", "nightlife"):
            regen = _apply_hashtag_sanitizers(regen, self.profile)
            regen_bluesky = _apply_hashtag_sanitizers(regen_bluesky, self.profile)

        if not is_usable(regen, story.title) or not is_usable(regen_bluesky, story.title):
            self.validation_metrics[slot_id] = (2, True)
            return regen, regen_bluesky, True, 2

        result2 = await _run_validator(regen)
        if result2.grounded:
            self.validation_metrics[slot_id] = (2, False)
            return regen, regen_bluesky, False, 2

        logger.warning(f"[SLOT {slot_id}] Second attempt also failed validation — skipping")
        self.validation_metrics[slot_id] = (2, True)
        return regen, regen_bluesky, True, 2

    async def create_batch(self) -> list[Post]:
        today = date.today()
        tomorrow = today + timedelta(days=1)
        weekday = today.weekday()  # 0=Mon … 4=Fri, 5=Sat, 6=Sun

        effective_posting_windows = self.profile.posting_windows
        skip_hour = self.profile.weekend_morning_skip_before_utc
        if weekday in (5, 6) and skip_hour is not None:
            effective_posting_windows = [
                w for w in self.profile.posting_windows
                if int(w["start"].split(":")[0]) >= skip_hour
            ]

        curator = Curator()
        if self.memory_service is not None:
            recent_titles = await self.memory_service.get_recent_raw_titles(n=30)
            curator.seed(recent_titles)

        # 1. Collect stories concurrently from all adapters
        results = await asyncio.gather(
            *[adapter.fetch(limit=50) for adapter in self.adapters],
            return_exceptions=True,
        )
        all_stories: list[RawStory] = []
        for r in results:
            if not isinstance(r, Exception):
                all_stories.extend(r)

        # 2. Deduplicate, relevance-filter, and drop unengageable threads
        unique_stories = curator.filter(all_stories)
        relevant_stories = [
            s for s in unique_stories
            if curator.is_relevant(s, self.profile) and curator.is_engageable(s)
        ]

        # 3. Distribute into slots
        dist = self.profile.slot_distribution
        tech_needed = dist.get("tech", 0)
        personal_needed = dist.get("personal", 0)
        raw_needed = dist.get("raw", 0)

        tech_pool = [s for s in relevant_stories if s.category == "TECH"]
        personal_pool = [s for s in relevant_stories if s.category == "PERSONAL"]

        # Rank by persona fit + source popularity so the model gets the
        # best candidates, not just the first-fetched ones.
        tech_pool.sort(key=lambda s: curator.score(s, self.profile), reverse=True)
        personal_pool.sort(key=lambda s: curator.score(s, self.profile), reverse=True)

        # 3a. Enrich top candidates until we hit each category's quota OR
        # run out of pool. If the top story 403s, we try the next-best one
        # — better than losing a slot to a single fetch failure.
        selected: list[tuple[RawStory, str]] = []
        if self.story_enricher is not None:
            selected.extend(await self._enrich_until(tech_pool, "tech", tech_needed))
            selected.extend(await self._enrich_until(personal_pool, "personal", personal_needed))
        else:
            for story in tech_pool[:tech_needed]:
                selected.append((story, "tech"))
            for story in personal_pool[:personal_needed]:
                selected.append((story, "personal"))

        # RAW slots don't need a real story — use a placeholder.
        # If the profile defines raw_thought_topics, inject one as story.summary
        # so the template has a concrete angle to write about.
        topics = list(self.profile.raw_thought_topics)
        random.shuffle(topics)
        topic_iter = iter(topics)
        for _ in range(raw_needed):
            topic = next(topic_iter, None)
            raw_story = RawStory(
                id=f"raw_{uuid.uuid4().hex[:8]}",
                title="Raw thought",
                url="https://example.com",
                source="internal",
                category="RAW",
                fetched_at=datetime.now(tz=timezone.utc),
                summary=topic,
            )
            selected.append((raw_story, "raw"))

        total_needed = tech_needed + personal_needed + raw_needed
        tech_filled = sum(1 for _, m in selected if m == "tech")
        personal_filled = sum(1 for _, m in selected if m == "personal")
        total_available = len(selected)
        if total_available < total_needed:
            logger.warning(
                f"Batch underflow: {total_available}/{total_needed} slots filled "
                f"(tech {tech_filled}/{tech_needed} from pool of {len(tech_pool)}, "
                f"personal {personal_filled}/{personal_needed} from pool of {len(personal_pool)})"
            )

        # Friday or Saturday night: 50% chance of a late-night nightlife post
        # Scheduled for next-day early hours
        if weekday in (4, 5) and random.random() < 0.5:
            logger.info(f"Adding nightlife slot (weekday={weekday})")
            nightlife_story = RawStory(
                id=f"nightlife_{uuid.uuid4().hex[:8]}",
                title=f"{self.profile.location} nightlife",
                url="https://example.com",
                source="internal",
                category="RAW",
                fetched_at=datetime.now(tz=timezone.utc),
            )
            selected.append((nightlife_story, "nightlife"))

        # 4. Pre-compute schedule times so Brain can use them in prompts
        raw_windows = self.profile.raw_posting_windows or self.profile.posting_windows
        nightlife_windows = self.profile.nightlife_posting_windows or [{"start": "00:00", "end": "03:00"}]

        non_raw_times = generate_schedule_times(
            sum(1 for _, m in selected if m not in ("raw", "nightlife")),
            effective_posting_windows,
        )
        raw_times = generate_schedule_times(
            sum(1 for _, m in selected if m == "raw"),
            raw_windows,
        )
        nightlife_times = generate_schedule_times(
            sum(1 for _, m in selected if m == "nightlife"),
            nightlife_windows,
            target_date=tomorrow,  # rave post is always next-day early morning
        )
        non_raw_iter = iter(non_raw_times)
        raw_iter = iter(raw_times)
        nightlife_iter = iter(nightlife_times)

        # 5. Generate posts sequentially (memory coherence)
        posts: list[Post] = []
        recent_openers: list[str] = []
        for i, (story, mood) in enumerate(selected):
            slot_id = f"slot_{i:03d}_{uuid.uuid4().hex[:6]}"
            if mood == "nightlife":
                scheduled_at = next(nightlife_iter)
            elif mood == "raw":
                scheduled_at = next(raw_iter)
            else:
                scheduled_at = next(non_raw_iter)

            mastodon_text = strip_title_prefix(
                await self.brain.generate_platform_text(
                    story, mood=mood, platform="mastodon", scheduled_at=scheduled_at,
                    char_limit=body_budget(story, "mastodon"),
                ),
                story.title,
            )
            bluesky_text = await self.brain.condense_to(mastodon_text, body_budget(story, "bluesky"))

            # Phase 0 sanitizers — applied after model output, before usability check
            mastodon_text = _apply_phrase_sanitizers(mastodon_text, self.profile, recent_openers)
            bluesky_text = _apply_phrase_sanitizers(bluesky_text, self.profile, recent_openers)
            if mood == "nightlife":
                mastodon_text = strip_clock_times(mastodon_text)
                bluesky_text = strip_clock_times(bluesky_text)
            if mood not in ("raw", "nightlife"):
                mastodon_text = _apply_hashtag_sanitizers(mastodon_text, self.profile)
                bluesky_text = _apply_hashtag_sanitizers(bluesky_text, self.profile)

            # Drop slot if the model produced nothing useful or just echoed the story title
            if not is_usable(mastodon_text, story.title) or not is_usable(bluesky_text, story.title):
                logger.warning(f"[SLOT {slot_id}] Unusable output for '{story.title}' — skipping slot")
                continue

            # Phase 1/2 — LLM-based validation (anti-hallucination / self-critique)
            mastodon_text, bluesky_text, validation_skipped, validation_attempts = await self._validate_and_maybe_regenerate(
                slot_id=slot_id,
                story=story,
                mood=mood,
                scheduled_at=scheduled_at,
                mastodon_text=mastodon_text,
                bluesky_text=bluesky_text,
                recent_openers=recent_openers,
            )
            if validation_skipped:
                logger.warning(f"[SLOT {slot_id}] Validation failed twice — skipping slot")
                continue

            recent_openers.insert(0, _first_sentence(mastodon_text))

            if mood in ("raw", "nightlife"):
                mastodon_text = HASHTAG_RE.sub("", mastodon_text).strip()
                bluesky_text = HASHTAG_RE.sub("", bluesky_text).strip()
                image_prompt = await self.brain.generate_image_prompt(mastodon_text, mood=mood)
                image_path = await self.image_service.generate(image_prompt, self.profile, slot_id=slot_id)
            else:
                image_prompt = None
                image_path = None

            mastodon_text = await finalize_post_text(mastodon_text, story, "mastodon", self.brain)
            bluesky_text = await finalize_post_text(bluesky_text, story, "bluesky", self.brain)
            post = Post(
                slot_id=slot_id,
                profile=self.profile.name,
                raw_story=story,
                refined_text=mastodon_text,
                mastodon_text=mastodon_text,
                bluesky_text=bluesky_text,
                image_prompt=image_prompt,
                image_path=image_path,
                scheduled_at=scheduled_at,
                status="PENDING",
            )
            posts.append(post)

        return posts

# Backward-compatible aliases for tests that import directly
_HASHTAG_RE = HASHTAG_RE
_body_budget = body_budget
_finalize_post_text = finalize_post_text
_strip_title_prefix = strip_title_prefix
_is_usable = is_usable
