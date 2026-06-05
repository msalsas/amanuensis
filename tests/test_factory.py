"""Tests for core/factory.py — written before implementation (TDD)."""
import pytest
from datetime import datetime, date
from unittest.mock import AsyncMock, MagicMock, patch
from config.schemas import RawStory, ProfileConfig, Post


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


def make_stories(n: int, category: str, source: str = "hn") -> list[RawStory]:
    return [
        RawStory(
            id=f"{source}_{i}",
            title=f"Story {i} ({category})",
            url=f"https://example.com/{source}/{i}",
            source=source,
            category=category,
            fetched_at=datetime(2026, 4, 12),
            points=100,  # above curator engagement threshold
        )
        for i in range(n)
    ]


@pytest.mark.asyncio
@patch("core.factory.date")
async def test_factory_creates_correct_slot_distribution(mock_date):
    from core.factory import BatchFactory

    mock_date.today.return_value = date(2026, 4, 14)  # Tuesday — no nightlife slot
    mock_date.side_effect = lambda *a, **kw: date(*a, **kw)

    profile = make_profile()

    # Mock adapters
    async def mock_tech_fetch(limit=10): return make_stories(10, "TECH", "hn")
    async def mock_personal_fetch(limit=10): return make_stories(10, "PERSONAL", "reddit")
    async def mock_raw_fetch(limit=10): return []

    mock_adapters = [
        MagicMock(fetch=mock_tech_fetch),
        MagicMock(fetch=mock_personal_fetch),
    ]

    mock_brain = AsyncMock()
    mock_brain._call_lm = AsyncMock(return_value="OK")
    mock_brain.generate_platform_text = AsyncMock(return_value="This is a generated post with enough content to pass the usability check.")
    mock_brain.condense_to = AsyncMock(return_value="Condensed bluesky text for this post.")
    mock_brain.generate_image_prompt = AsyncMock(return_value="Image prompt here.")

    mock_image_svc = AsyncMock()
    mock_image_svc.generate = AsyncMock(return_value="/path/to/image.png")

    factory = BatchFactory(
        profile=profile,
        adapters=mock_adapters,
        brain=mock_brain,
        image_service=mock_image_svc,
    )

    posts = await factory.create_batch()

    tech_posts = [p for p in posts if p.raw_story.category == "TECH"]
    personal_posts = [p for p in posts if p.raw_story.category == "PERSONAL"]
    raw_posts = [p for p in posts if p.raw_story.category == "RAW"]

    assert len(posts) == 8
    assert len(tech_posts) == 5
    assert len(personal_posts) == 2
    assert len(raw_posts) == 1


@pytest.mark.asyncio
async def test_factory_all_posts_status_pending():
    from core.factory import BatchFactory

    profile = make_profile()

    async def mock_tech_fetch(limit=10): return make_stories(10, "TECH", "hn")
    async def mock_personal_fetch(limit=10): return make_stories(10, "PERSONAL", "reddit")

    mock_adapters = [
        MagicMock(fetch=mock_tech_fetch),
        MagicMock(fetch=mock_personal_fetch),
    ]

    mock_brain = AsyncMock()
    mock_brain._call_lm = AsyncMock(return_value="OK")
    mock_brain.generate_platform_text = AsyncMock(return_value="This is a generated post with enough content to pass the usability check.")
    mock_brain.condense_to = AsyncMock(return_value="Condensed bluesky text for this post.")
    mock_brain.generate_image_prompt = AsyncMock(return_value="Prompt.")

    mock_image_svc = AsyncMock()
    mock_image_svc.generate = AsyncMock(return_value="/path/img.png")

    factory = BatchFactory(
        profile=profile,
        adapters=mock_adapters,
        brain=mock_brain,
        image_service=mock_image_svc,
    )
    posts = await factory.create_batch()

    assert all(p.status == "PENDING" for p in posts)


@pytest.mark.asyncio
@patch("core.factory.date")
async def test_factory_returns_empty_when_all_adapters_fail(mock_date):
    """All adapters raising exceptions must not crash the factory — returns empty list."""
    mock_date.today.return_value = date(2026, 4, 14)  # Tuesday — no nightlife slot
    mock_date.side_effect = lambda *a, **kw: date(*a, **kw)

    from core.factory import BatchFactory

    profile = make_profile()

    async def failing_fetch(limit=10):
        raise ConnectionError("adapter down")

    mock_brain = AsyncMock()
    mock_brain._call_lm = AsyncMock(return_value="OK")
    mock_brain.generate_platform_text = AsyncMock(return_value="This is a generated post with enough content to pass the usability check.")
    mock_brain.condense_to = AsyncMock(return_value="Condensed bluesky text for this post.")
    mock_brain.generate_image_prompt = AsyncMock(return_value="Prompt.")
    mock_image_svc = AsyncMock()
    mock_image_svc.generate = AsyncMock(return_value="/path/img.png")

    factory = BatchFactory(
        profile=profile,
        adapters=[MagicMock(fetch=failing_fetch), MagicMock(fetch=failing_fetch)],
        brain=mock_brain,
        image_service=mock_image_svc,
    )
    posts = await factory.create_batch()

    # No crash. TECH+PERSONAL pools are empty but RAW slot is always generated internally.
    raw_posts = [p for p in posts if p.raw_story.category == "RAW"]
    tech_posts = [p for p in posts if p.raw_story.category == "TECH"]
    personal_posts = [p for p in posts if p.raw_story.category == "PERSONAL"]
    assert len(tech_posts) == 0
    assert len(personal_posts) == 0
    assert len(raw_posts) == 1  # RAW slot never depends on adapters
    assert mock_brain.generate_image_prompt.call_count == 1


@pytest.mark.asyncio
async def test_skips_slot_when_bluesky_text_is_title_echo():
    """Factory must drop a slot when condense_to returns just the story title for Bluesky."""
    from core.factory import BatchFactory

    profile = make_profile()
    async def mock_fetch(limit=10): return make_stories(1, "TECH", "hn")
    mock_adapters = [MagicMock(fetch=mock_fetch)]

    mock_brain = AsyncMock()
    mock_brain._call_lm = AsyncMock(return_value="OK")
    mock_brain.generate_platform_text = AsyncMock(return_value="This is a sufficiently long mastodon post that should pass.")
    mock_brain.condense_to = AsyncMock(return_value="Condensed bluesky text for this post.")
    mock_brain.condense_to = AsyncMock(return_value="Story 0 (TECH)")  # title echo — should be rejected
    mock_brain.generate_image_prompt = AsyncMock(return_value="Prompt.")

    mock_image_svc = AsyncMock()
    mock_image_svc.generate = AsyncMock(return_value="/path/img.png")

    factory = BatchFactory(
        profile=profile,
        adapters=mock_adapters,
        brain=mock_brain,
        image_service=mock_image_svc,
    )
    posts = await factory.create_batch()

    tech_posts = [p for p in posts if p.raw_story.category == "TECH"]
    assert len(tech_posts) == 0, "TECH slot with title-echo bluesky_text must be dropped"


@pytest.mark.asyncio
async def test_factory_curator_filters_banned_topics():
    from core.factory import BatchFactory

    profile = make_profile()  # banned: ["celebrity"]

    async def mock_fetch(limit=10):
        stories = make_stories(8, "TECH", "hn")
        # Inject a banned-topic story
        stories.append(RawStory(
            id="hn_banned",
            title="Celebrity drama at tech conference",
            url="https://example.com/celeb",
            source="hn",
            category="TECH",
            fetched_at=datetime(2026, 4, 12),
        ))
        return stories

    mock_adapters = [MagicMock(fetch=mock_fetch)]

    mock_brain = AsyncMock()
    mock_brain._call_lm = AsyncMock(return_value="OK")
    mock_brain.generate_platform_text = AsyncMock(return_value="This is a generated post with enough content to pass the usability check.")
    mock_brain.condense_to = AsyncMock(return_value="Condensed bluesky text for this post.")
    mock_brain.generate_image_prompt = AsyncMock(return_value="Prompt.")

    mock_image_svc = AsyncMock()
    mock_image_svc.generate = AsyncMock(return_value="/path/img.png")

    factory = BatchFactory(
        profile=profile,
        adapters=mock_adapters,
        brain=mock_brain,
        image_service=mock_image_svc,
    )
    posts = await factory.create_batch()

    titles = [p.raw_story.title for p in posts]
    assert not any("Celebrity" in t for t in titles)


@pytest.mark.asyncio
async def test_finalize_post_text_appends_for_external_story():
    from core.factory import _finalize_post_text
    story = RawStory(
        id="hn_1", title="t", url="https://news.ycombinator.com/item?id=1",
        source="hn", category="TECH", fetched_at=datetime(2026, 4, 12),
    )
    brain = AsyncMock()
    out = await _finalize_post_text("Rust is great", story, "mastodon", brain)
    assert out.endswith("https://news.ycombinator.com/item?id=1")
    assert "Rust is great" in out
    brain.condense_to.assert_not_called()


@pytest.mark.asyncio
async def test_finalize_post_text_skips_internal_story():
    from core.factory import _finalize_post_text
    story = RawStory(
        id="raw_1", title="t", url="https://example.com",
        source="internal", category="RAW", fetched_at=datetime(2026, 4, 12),
    )
    brain = AsyncMock()
    out = await _finalize_post_text("midnight thought", story, "mastodon", brain)
    assert out == "midnight thought"
    brain.condense_to.assert_not_called()


@pytest.mark.asyncio
async def test_finalize_post_text_shortens_via_llm_when_body_too_long():
    from core.factory import _finalize_post_text
    url = "https://example.com/a/very/long/path/to/the/story/page"
    story = RawStory(
        id="hn_1", title="t", url=url,
        source="hn", category="TECH", fetched_at=datetime(2026, 4, 12),
    )
    body = "x" * 280  # leaves no room for "\n\n" + 53-char URL within 300
    brain = AsyncMock()
    brain.condense_to = AsyncMock(return_value="shortened body")
    out = await _finalize_post_text(body, story, "bluesky", brain)
    assert out.endswith(url)
    brain.condense_to.assert_called_once()
    # budget passed to condense_to should leave exact room for the URL
    budget = brain.condense_to.call_args[0][1]
    assert budget + len(f"\n\n{url}") == 300


@pytest.mark.asyncio
@patch("core.factory.date")
async def test_factory_appends_url_to_generated_posts(mock_date):
    from core.factory import BatchFactory
    mock_date.today.return_value = date(2026, 4, 14)
    mock_date.side_effect = lambda *a, **kw: date(*a, **kw)

    profile = make_profile()
    async def mock_fetch(limit=10):
        return [RawStory(
            id="hn_1", title="Story", url="https://example.com/story/42",
            source="hn", category="TECH", fetched_at=datetime(2026, 4, 12),
            points=100,
        )]
    mock_adapters = [MagicMock(fetch=mock_fetch)]
    mock_brain = AsyncMock()
    mock_brain._call_lm = AsyncMock(return_value="OK")
    mock_brain.generate_platform_text = AsyncMock(return_value="Short take on the story body here.")
    mock_brain.condense_to = AsyncMock(return_value="Condensed bluesky take on the story.")
    mock_brain.generate_image_prompt = AsyncMock(return_value="prompt")
    mock_image_svc = AsyncMock()
    mock_image_svc.generate = AsyncMock(return_value="/p/img.png")

    factory = BatchFactory(profile=profile, adapters=mock_adapters, brain=mock_brain, image_service=mock_image_svc)
    posts = await factory.create_batch()
    tech_posts = [p for p in posts if p.raw_story.category == "TECH"]
    assert tech_posts, "expected at least one tech post"
    p = tech_posts[0]
    assert p.mastodon_text.endswith("https://example.com/story/42")
    assert p.bluesky_text.endswith("https://example.com/story/42")


@pytest.mark.asyncio
async def test_enrich_until_skips_failures_and_picks_next_candidate():
    """If the top-ranked candidates fail enrichment, the factory should try
    the next candidates in the pool until `target` succeed."""
    from core.factory import BatchFactory

    profile = make_profile()
    factory = BatchFactory(
        profile=profile, adapters=[], brain=AsyncMock(),
        image_service=AsyncMock(), story_enricher=MagicMock(),
    )

    # Pool of 5 candidates; enricher returns None for the first two, then
    # echoes the story (treated as a successful enrichment) for the rest.
    pool = make_stories(5, "TECH")
    call_log: list[str] = []

    async def fake_enrich(story: RawStory):
        call_log.append(story.id)
        if story.id in ("hn_0", "hn_1"):
            return None
        return story.model_copy(update={"summary": f"summary for {story.id}", "body": "body"})

    factory.story_enricher.enrich = fake_enrich
    out = await factory._enrich_until(pool, "tech", target=2)

    assert len(out) == 2
    assert [s.id for s, _ in out] == ["hn_2", "hn_3"]  # skipped first two failures
    assert call_log == ["hn_0", "hn_1", "hn_2", "hn_3"]  # stopped after 2 successes
    assert all(mood == "tech" for _, mood in out)
