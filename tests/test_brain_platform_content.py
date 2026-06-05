"""Tests for Brain.generate_platform_text and _truncate_to — written before implementation (TDD)."""
import pytest
from datetime import datetime, timezone
from unittest.mock import AsyncMock
import httpx
import respx
from config.schemas import RawStory, ProfileConfig


def make_profile() -> ProfileConfig:
    return ProfileConfig(
        name="AlexaPavlova",
        handle="@alexa_pavlova",
        location="Berlin, Germany",
        lora={"name": "41ex4_p4v10v4", "trigger_word": "41ex4_p4v10v4", "weight": 0.3},
        image_dimensions="1024x1024",
        system_prompt_template="system_prompt.j2",
        mood_templates={"tech": "tech_critique.j2", "personal": "lifestyle.j2", "raw": "raw_thought.j2"},
        banned_topics=[],
        daily_slots=8,
        slot_distribution={"tech": 5, "personal": 2, "raw": 1},
        posting_windows=[{"start": "09:00", "end": "10:30"}],
    )


def make_story() -> RawStory:
    return RawStory(
        id="hn_1",
        title="Rust beats C++ again",
        url="https://example.com/rust",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )


MOCK_LM_RESPONSE = {
    "choices": [{"message": {"content": "Rust. Still winning. #rustlang #foss"}}]
}


def make_brain():
    from core.brain import Brain
    mem = AsyncMock()
    mem.get_recent_context = AsyncMock(return_value="")
    return Brain(
        profile=make_profile(),
        memory_service=mem,
        lmstudio_base_url="http://localhost:1234",
        profile_slug="alexa",
    )


@pytest.mark.asyncio
async def test_generate_platform_text_mastodon_uses_mastodon_template():
    """generate_platform_text with platform='mastodon' should call LM and return a string."""
    brain = make_brain()

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=MOCK_LM_RESPONSE)
        )
        text = await brain.generate_platform_text(make_story(), mood="tech", platform="mastodon")

    assert isinstance(text, str)
    assert len(text) > 0
    assert len(text) <= 500


@pytest.mark.asyncio
async def test_generate_platform_text_bluesky_condenses_to_300():
    """generate_platform_text with platform='bluesky' must respect 300-char limit via LLM condensation."""
    brain = make_brain()

    over_limit = {"choices": [{"message": {"content": "B" * 400}}]}
    within_limit = {"choices": [{"message": {"content": "B" * 290}}]}

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, json=over_limit),
                httpx.Response(200, json=within_limit),
            ]
        )
        text = await brain.generate_platform_text(make_story(), mood="tech", platform="bluesky")

    assert len(text) <= 300


@pytest.mark.asyncio
async def test_generate_platform_text_falls_back_to_base_template():
    """When platform template doesn't exist, generate_platform_text falls back to the base mood template.

    Uses 'mastodon' (a known platform) with a custom profile that has no mastodon-specific
    template — the system should fall back to the base mood template without error.
    """
    from core.brain import Brain
    from config.schemas import ProfileConfig, RawStory
    from datetime import datetime, timezone

    # Profile with NO platform-specific templates — only mood templates
    profile = ProfileConfig(
        name="AlexaPavlova",
        handle="@alexa_pavlova",
        location="Berlin, Germany",
        lora={"name": "41ex4_p4v10v4", "trigger_word": "41ex4_p4v10v4", "weight": 0.3},
        image_dimensions="1024x1024",
        system_prompt_template="system_prompt.j2",
        mood_templates={"tech": "tech_critique.j2"},  # No mastodon-specific template
        banned_topics=[],
        daily_slots=8,
        slot_distribution={"tech": 5},
        posting_windows=[{"start": "09:00", "end": "10:30"}],
    )

    story = RawStory(
        id="hn_1",
        title="Rust beats C++ again",
        url="https://example.com/rust",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )

    brain = Brain(profile=profile, memory_service=AsyncMock(return_value=""), lmstudio_base_url="http://localhost:1234", profile_slug="alexa")

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=MOCK_LM_RESPONSE)
        )
        # 'mastodon' platform has no template in this profile — should fall back to base mood template
        text = await brain.generate_platform_text(story, mood="tech", platform="mastodon")

    assert isinstance(text, str)
    assert len(text) > 0


def test_truncate_to_respects_limit():
    """truncate_to must cut at word boundary and never exceed the limit."""
    from core.text_sanitizer import truncate_to

    # Under limit — unchanged
    short = "hello world"
    assert truncate_to(short, 280) == short

    # Exactly at limit
    exact = "a" * 280
    assert truncate_to(exact, 280) == exact

    # Over limit — truncated at word boundary
    over = ("hello world " * 30).strip()
    result = truncate_to(over, 300)
    assert len(result) <= 300
    assert not result.endswith(" ")

    # Works for different limits
    result_500 = truncate_to("x " * 300, 500)
    assert len(result_500) <= 500

    result_150 = truncate_to("word " * 50, 150)
    assert len(result_150) <= 150
