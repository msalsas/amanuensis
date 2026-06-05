"""Tests for core/brain.py — written before implementation (TDD)."""
import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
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
        banned_topics=["celebrity"],
        daily_slots=8,
        slot_distribution={"tech": 5, "personal": 2, "raw": 1},
        posting_windows=[{"start": "09:00", "end": "10:30"}],
    )


def make_story(category="TECH") -> RawStory:
    return RawStory(
        id="hn_1",
        title="Rust beats C++ in benchmarks again",
        url="https://example.com/rust",
        source="hn",
        category=category,
        fetched_at=datetime(2026, 4, 12),
    )


def test_brain_raises_on_bad_profile_slug():
    """Brain must fail loudly when the prompts directory doesn't exist."""
    from core.brain import Brain
    memory_service = AsyncMock()
    with pytest.raises(FileNotFoundError, match="Prompt directory not found"):
        Brain(
            profile=make_profile(),
            memory_service=memory_service,
            lmstudio_base_url="http://localhost:1234",
            profile_slug="nonexistent_profile_xyz",
        )


MOCK_LM_RESPONSE = {
    "choices": [
        {"message": {"content": "Rust does it again. No surprise there."}}
    ]
}

MOCK_LM_IMAGE_RESPONSE = {
    "choices": [
        {"message": {"content": "A terminal showing Rust benchmark results, dark theme, 8k detail"}}
    ]
}


@pytest.mark.asyncio
async def test_brain_generate_platform_text_returns_string():
    from core.brain import Brain
    import respx
    import httpx

    memory_service = AsyncMock()
    memory_service.get_recent_context = AsyncMock(return_value="slot_001: Prior post")

    profile = make_profile()
    brain = Brain(profile=profile, memory_service=memory_service, lmstudio_base_url="http://localhost:1234", profile_slug="alexa")

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=MOCK_LM_RESPONSE)
        )
        text = await brain.generate_platform_text(make_story(), mood="tech", platform="mastodon")

    assert isinstance(text, str)
    assert len(text) > 0


@pytest.mark.asyncio
async def test_brain_output_respects_platform_limit():
    from core.brain import Brain
    import respx
    import httpx

    long_text = "A" * 600
    condensed_text = "A" * 490
    over_limit = {"choices": [{"message": {"content": long_text}}]}
    within_limit = {"choices": [{"message": {"content": condensed_text}}]}

    memory_service = AsyncMock()
    memory_service.get_recent_context = AsyncMock(return_value="")

    profile = make_profile()
    brain = Brain(profile=profile, memory_service=memory_service, lmstudio_base_url="http://localhost:1234", profile_slug="alexa")

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, json=over_limit),
                httpx.Response(200, json=within_limit),
            ]
        )
        text = await brain.generate_platform_text(make_story(), mood="tech", platform="mastodon")

    assert len(text) <= 500


@pytest.mark.asyncio
async def test_brain_condenses_via_llm_when_over_limit():
    from core.brain import Brain
    import respx
    import httpx

    text_over_limit = ("hello world " * 46) + "extra"  # > 500 chars
    condensed = "hello world condensed"
    over_limit = {"choices": [{"message": {"content": text_over_limit}}]}
    within_limit = {"choices": [{"message": {"content": condensed}}]}

    memory_service = AsyncMock()
    memory_service.get_recent_context = AsyncMock(return_value="")

    profile = make_profile()
    brain = Brain(profile=profile, memory_service=memory_service, lmstudio_base_url="http://localhost:1234", profile_slug="alexa")

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, json=over_limit),
                httpx.Response(200, json=within_limit),
            ]
        )
        text = await brain.generate_platform_text(make_story(), mood="tech", platform="mastodon")

    assert len(text) <= 500
    assert text == condensed


@pytest.mark.asyncio
async def test_brain_injects_memory_context():
    from core.brain import Brain
    import respx
    import httpx

    memory_service = AsyncMock()
    memory_service.get_recent_titles = AsyncMock(return_value="- A Previous Topic\n- Another Topic")

    profile = make_profile()
    brain = Brain(profile=profile, memory_service=memory_service, lmstudio_base_url="http://localhost:1234", profile_slug="alexa")

    captured_payloads = []

    def capture_request(request):
        import json
        captured_payloads.append(json.loads(request.content))
        return httpx.Response(200, json=MOCK_LM_RESPONSE)

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(side_effect=capture_request)
        await brain.generate_platform_text(make_story(), mood="tech", platform="mastodon")

    memory_service.get_recent_titles.assert_called_once()
    assert len(captured_payloads) >= 1
    first_call_content = " ".join(
        m.get("content", "") for m in captured_payloads[0].get("messages", [])
    )
    assert "A Previous Topic" in first_call_content


@pytest.mark.asyncio
async def test_brain_raises_on_malformed_lm_response():
    """Malformed LM response must raise RuntimeError with descriptive message — not silently produce empty text."""
    from core.brain import Brain
    import respx
    import httpx

    memory_service = AsyncMock()
    memory_service.get_recent_context = AsyncMock(return_value="")

    brain = Brain(
        profile=make_profile(),
        memory_service=memory_service,
        lmstudio_base_url="http://localhost:1234",
        profile_slug="alexa",
    )

    bad_response = {"error": "model not loaded"}  # no 'choices' key

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=bad_response)
        )
        with pytest.raises(RuntimeError, match="Malformed response from LMStudio"):
            await brain.generate_platform_text(make_story(), mood="tech", platform="mastodon")


def test_clean_post_text_collapses_whitespace_after_url_removal():
    """After URL removal, runs of spaces must collapse so text reads cleanly."""
    from core.text_sanitizer import clean_post_text
    assert clean_post_text("hello https://x.com world") == "hello world"
    assert clean_post_text("a https://one.com b https://two.com c") == "a b c"
    # Whitespace at boundaries (start/end) still stripped
    assert clean_post_text("https://x.com  hello") == "hello"


@pytest.mark.asyncio
async def test_call_lm_retries_on_transient_failure_then_succeeds():
    """LMStudio briefly down → retry per LM_RETRY_BACKOFF_SECONDS, then succeed."""
    from core.brain import Brain
    import respx
    import httpx

    memory_service = AsyncMock()
    memory_service.get_recent_context = AsyncMock(return_value="")
    brain = Brain(
        profile=make_profile(),
        memory_service=memory_service,
        lmstudio_base_url="http://localhost:1234",
        profile_slug="alexa",
    )

    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("server down")
        return httpx.Response(200, json=MOCK_LM_RESPONSE)

    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    with patch("asyncio.sleep", side_effect=fake_sleep):
        async with respx.mock(assert_all_called=False) as mock:
            mock.post("http://localhost:1234/v1/chat/completions").mock(side_effect=flaky)
            result = await brain._call_lm("system", "user")

    assert result == "Rust does it again. No surprise there."
    assert calls["n"] == 3
    from config.retries import DEFAULT_RETRY_BACKOFF_SECONDS
    assert sleeps == list(DEFAULT_RETRY_BACKOFF_SECONDS[:2])  # waited before 2nd & 3rd attempt


@pytest.mark.asyncio
async def test_call_lm_gives_up_after_exhausting_retries():
    """Persistent LMStudio failure should raise after all retries exhausted."""
    from core.brain import Brain
    from config.retries import DEFAULT_RETRY_BACKOFF_SECONDS
    import respx
    import httpx

    memory_service = AsyncMock()
    memory_service.get_recent_context = AsyncMock(return_value="")
    brain = Brain(
        profile=make_profile(),
        memory_service=memory_service,
        lmstudio_base_url="http://localhost:1234",
        profile_slug="alexa",
    )

    calls = {"n": 0}

    def always_fails(request):
        calls["n"] += 1
        raise httpx.ConnectError("server down")

    async def fake_sleep(seconds):
        pass

    with patch("asyncio.sleep", side_effect=fake_sleep):
        async with respx.mock(assert_all_called=False) as mock:
            mock.post("http://localhost:1234/v1/chat/completions").mock(side_effect=always_fails)
            with pytest.raises(httpx.ConnectError):
                await brain._call_lm("system", "user")

    assert calls["n"] == len(DEFAULT_RETRY_BACKOFF_SECONDS) + 1


def test_strip_banned_hashtags_removes_banned_keeps_allowed():
    from core.text_sanitizer import strip_banned_hashtags
    text = "great take on observability #MondayMotivation #rustlang #WFH"
    out = strip_banned_hashtags(text, ["MondayMotivation", "WFH"])
    assert "#MondayMotivation" not in out
    assert "#WFH" not in out
    assert "#rustlang" in out


def test_strip_banned_hashtags_is_case_insensitive():
    from core.text_sanitizer import strip_banned_hashtags
    text = "post body #mondaymotivation"
    out = strip_banned_hashtags(text, ["MondayMotivation"])
    assert "#mondaymotivation" not in out


def test_strip_banned_hashtags_empty_list_is_passthrough():
    from core.text_sanitizer import strip_banned_hashtags
    text = "post #rustlang #wasm"
    assert strip_banned_hashtags(text, []) == text


@pytest.mark.asyncio
async def test_condense_to_preserves_hashtags_even_if_llm_mutates():
    """Regression: LLM has been observed changing #documentation_drift → #docu_drift."""
    from core.brain import Brain
    import respx
    import httpx

    profile = make_profile()
    memory_service = AsyncMock()
    brain = Brain(
        profile=profile, memory_service=memory_service,
        lmstudio_base_url="http://localhost:1234", profile_slug="alexa",
    )

    original = ("x" * 280) + " #documentation_drift #rustlang"
    # LLM returns mutated hashtags — we must ignore them
    mutated = {"choices": [{"message": {"content": "short body #docu_drift #rust"}}]}

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=mutated)
        )
        out = await brain.condense_to(original, 300)

    assert "#documentation_drift" in out
    assert "#rustlang" in out
    assert "#docu_drift" not in out
    assert "#rust " not in out  # the standalone mutated #rust, not #rustlang


@pytest.mark.asyncio
async def test_condense_to_drops_banned_hashtags():
    from core.brain import Brain
    import respx
    import httpx

    profile = make_profile()
    profile.banned_hashtags = ["MondayMotivation", "WFH"]
    memory_service = AsyncMock()
    brain = Brain(
        profile=profile, memory_service=memory_service,
        lmstudio_base_url="http://localhost:1234", profile_slug="alexa",
    )

    original = ("x" * 280) + " #rustlang #MondayMotivation"
    resp = {"choices": [{"message": {"content": "shortened body"}}]}

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=resp)
        )
        out = await brain.condense_to(original, 300)

    assert "#rustlang" in out
    assert "#MondayMotivation" not in out


@pytest.mark.asyncio
async def test_generate_platform_text_strips_banned_hashtags():
    from core.brain import Brain
    import respx
    import httpx

    profile = make_profile()
    profile.banned_hashtags = ["MondayMotivation"]
    memory_service = AsyncMock()
    memory_service.get_recent_context = AsyncMock(return_value="")
    brain = Brain(
        profile=profile, memory_service=memory_service,
        lmstudio_base_url="http://localhost:1234", profile_slug="alexa",
    )

    resp = {"choices": [{"message": {"content": "Short take. #rustlang #MondayMotivation"}}]}
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=resp)
        )
        out = await brain.generate_platform_text(make_story(), mood="tech", platform="mastodon")

    assert "#rustlang" in out
    assert "#MondayMotivation" not in out
