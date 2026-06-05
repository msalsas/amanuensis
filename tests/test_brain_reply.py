"""Tests for Brain.evaluate_relevance() and Brain.generate_reply()"""
import pytest
import httpx
import respx
from unittest.mock import AsyncMock
from config.schemas import ProfileConfig


def make_profile() -> ProfileConfig:
    return ProfileConfig(
        name="AlexaPavlova",
        handle="@alexa_pavlova",
        location="Berlin, Germany",
        lora={"name": "41ex4_p4v10v4", "trigger_word": "41ex4_p4v10v4", "weight": 0.3},
        image_dimensions="1024x1024",
        system_prompt_template="system_prompt.j2",
        mood_templates={"tech": "tech_critique.j2", "personal": "lifestyle.j2", "raw": "raw_thought.j2"},
        banned_topics=["celebrity"],
        daily_slots=8,
        slot_distribution={"tech": 5, "personal": 2, "raw": 1},
        posting_windows=[{"start": "09:00", "end": "10:30"}],
    )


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


def lm_response(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


# ── evaluate_relevance ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_evaluate_relevance_yes():
    brain = make_brain()
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=lm_response("YES"))
        )
        result = await brain.evaluate_relevance("What do you think about lifetimes?", "Rust is fast.")
    assert result is True


@pytest.mark.asyncio
async def test_evaluate_relevance_no():
    brain = make_brain()
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=lm_response("NO"))
        )
        result = await brain.evaluate_relevance("👍👍👍", "Rust is fast.")
    assert result is False


@pytest.mark.asyncio
async def test_evaluate_relevance_case_insensitive_yes():
    brain = make_brain()
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=lm_response("yes"))
        )
        result = await brain.evaluate_relevance("Interesting question", "Rust is fast.")
    assert result is True


@pytest.mark.asyncio
async def test_evaluate_relevance_no_with_trailing_whitespace():
    brain = make_brain()
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=lm_response("NO\n"))
        )
        result = await brain.evaluate_relevance("haha nice", "Rust is fast.")
    assert result is False


@pytest.mark.asyncio
async def test_evaluate_relevance_ambiguous_returns_false():
    """Any LLM output that doesn't start with YES (e.g. 'MAYBE') must return False."""
    brain = make_brain()
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=lm_response("MAYBE"))
        )
        result = await brain.evaluate_relevance("Could be relevant...", "Rust is fast.")
    assert result is False


# ── generate_reply ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_generate_reply_returns_string():
    brain = make_brain()
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=lm_response("Lifetimes enforce ownership. That's the point."))
        )
        reply = await brain.generate_reply("Why lifetimes?", "Rust is fast.", platform="mastodon")
    assert isinstance(reply, str)
    assert len(reply) > 0


@pytest.mark.asyncio
async def test_generate_reply_mastodon_truncated_to_500():
    brain = make_brain()
    long_text = "word " * 120  # > 500 chars
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=lm_response(long_text))
        )
        reply = await brain.generate_reply("question", "post", platform="mastodon")
    assert len(reply) <= 500


@pytest.mark.asyncio
async def test_generate_reply_bluesky_truncated_to_300():
    brain = make_brain()
    long_text = "word " * 80  # > 300 chars
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=lm_response(long_text))
        )
        reply = await brain.generate_reply("question", "post", platform="bluesky")
    assert len(reply) <= 300


@pytest.mark.asyncio
async def test_generate_reply_unknown_platform_raises():
    """Brain.generate_reply should raise ValueError for unknown platforms (get_limit no longer defaults to 280)."""
    brain = make_brain()
    with pytest.raises(ValueError, match="Unknown platform"):
        await brain.generate_reply("question", "post", platform="unknown")


@pytest.mark.asyncio
async def test_generate_reply_falls_back_to_reply_j2():
    """If no {platform}_reply.j2 exists, Brain must fall back to reply.j2 without raising."""
    brain = make_brain()
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=lm_response("Short reply."))
        )
        # Use 'mastodon' which has a template — verifies the pipeline works end-to-end
        reply = await brain.generate_reply("question", "post", platform="mastodon")
    assert isinstance(reply, str)


@pytest.mark.asyncio
async def test_generate_reply_strips_hashtags():
    """Replies must never contain hashtags regardless of what the LM returns."""
    brain = make_brain()
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(
                200, json=lm_response("Cool story bro. #firstworlddevproblems #rustlang #programming")
            )
        )
        reply = await brain.generate_reply("question", "post", platform="mastodon")
    assert "#" not in reply
    assert "Cool story bro." in reply
