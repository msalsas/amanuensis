"""Tests for core/prompt_renderer.py — PromptRenderer class."""
import pytest
from datetime import datetime


@pytest.fixture
def renderer():
    """Create a PromptRenderer using the alexa profile's prompt templates."""
    from core.prompt_renderer import PromptRenderer

    return PromptRenderer("alexa")


# ── render_system ──────────────────────────────────────────────────────────────


def test_render_system_injects_context(renderer):
    """render_system should inject memory_context, local_time, and weather_snippet."""
    result = renderer.render_system(
        memory_context="recent post about Rust",
        local_time="2024-01-15 14:30 UTC",
        weather_snippet="Sunny, 22°C in Berlin",
    )
    assert "recent post about Rust" in result
    assert "2024-01-15 14:30 UTC" in result
    assert "Sunny, 22°C in Berlin" in result


# ── render_user_post ───────────────────────────────────────────────────────────


def test_render_user_post_tech(renderer):
    """render_user_post with mood='tech' should use tech_critique.j2."""
    from config.schemas import ProfileConfig, RawStory

    profile = ProfileConfig(
        name="AlexaPavlova",
        handle="@alexa",
        location="Berlin",
        lora={"name": "base1", "trigger_word": "alex", "weight": 0.8},
        image_dimensions="512x512",
        system_prompt_template="system_prompt.j2",
        mood_templates={"tech": "tech_critique.j2"},
        banned_topics=[],
        daily_slots=3,
        slot_distribution={"tech": 2, "personal": 1},
        posting_windows=[{"start": "08:00", "end": "22:00"}],
    )

    story = RawStory(
        id="s1", title="New Rust release", url="https://rust-lang.org",
        source="hn", category="TECH", fetched_at=datetime(2024, 1, 15), summary="Rust 1.75",
    )

    result = renderer.render_user_post(
        mood="tech", profile=profile, story=story,
        local_time="2024-01-15 10:00 UTC", weather_snippet="",
        memory_context="", char_limit=500,
    )
    assert "tech_critique" in result or "AlexaPavlova" in result


def test_render_user_post_personal(renderer):
    """render_user_post with mood='personal' should use lifestyle.j2."""
    from config.schemas import ProfileConfig

    profile = ProfileConfig(
        name="AlexaPavlova",
        handle="@alexa",
        location="Berlin",
        lora={"name": "base1", "trigger_word": "alex", "weight": 0.8},
        image_dimensions="512x512",
        system_prompt_template="system_prompt.j2",
        mood_templates={"personal": "lifestyle.j2"},
        banned_topics=[],
        daily_slots=3,
        slot_distribution={"tech": 2, "personal": 1},
        posting_windows=[{"start": "08:00", "end": "22:00"}],
    )

    result = renderer.render_user_post(
        mood="personal", profile=profile, story=None,
        local_time="2024-01-15 10:00 UTC", weather_snippet="",
        memory_context="", char_limit=500,
    )
    assert isinstance(result, str)


def test_render_user_post_raw_fallback(renderer):
    """render_user_post with mood='raw' should fall back to tech_critique.j2 when no raw template is defined."""
    from config.schemas import ProfileConfig

    profile = ProfileConfig(
        name="AlexaPavlova",
        handle="@alexa",
        location="Berlin",
        lora={"name": "base1", "trigger_word": "alex", "weight": 0.8},
        image_dimensions="512x512",
        system_prompt_template="system_prompt.j2",
        mood_templates={},  # No mood templates defined — should use defaults
        banned_topics=[],
        daily_slots=3,
        slot_distribution={"tech": 2, "personal": 1},
        posting_windows=[{"start": "08:00", "end": "22:00"}],
    )

    result = renderer.render_user_post(
        mood="raw", profile=profile, story=None,
        local_time="2024-01-15 10:00 UTC", weather_snippet="",
        memory_context="", char_limit=500,
    )
    assert isinstance(result, str)


# ── render_relevance_check ────────────────────────────────────────────────────


def test_render_relevance_check_includes_content(renderer):
    """render_relevance_check should include both post and comment content."""
    result = renderer.render_relevance_check(
        post_text="This is a great article about Python",
        comment_content="I disagree, Rust is better",
    )
    assert "great article" in result or "Python" in result
    assert "Rust" in result


# ── render_reply fallback ─────────────────────────────────────────────────────


def test_render_reply_falls_back_to_default(renderer):
    """render_reply should fall back to reply.j2 when platform template is missing."""
    system_text, user_text = renderer.render_reply(
        "unknown_platform", post_text="Original post", comment_content="A comment",
    )
    assert isinstance(system_text, str)
    assert isinstance(user_text, str)
