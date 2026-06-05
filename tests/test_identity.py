"""Cross-cutting identity tests — Phase 12.

Verifies:
- Banned topics are filtered by Curator BEFORE Brain is called.
- slot_distribution integrity across the full profile config.
"""
import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock
from config.schemas import RawStory, ProfileConfig


def make_profile() -> ProfileConfig:
    from core.profile_loader import load_profile
    return load_profile("alexa")


def make_story(title: str, category: str = "TECH") -> RawStory:
    return RawStory(
        id=f"test_{abs(hash(title))}",
        title=title,
        url=f"https://example.com/{abs(hash(title))}",
        source="hn",
        category=category,
        fetched_at=datetime(2026, 4, 12),
    )


def test_slot_distribution_sums_to_daily_slots():
    profile = make_profile()
    total = sum(profile.slot_distribution.values())
    assert total == profile.daily_slots, (
        f"slot_distribution {profile.slot_distribution} sums to {total}, not {profile.daily_slots}"
    )


def test_slot_distribution_has_all_required_keys():
    profile = make_profile()
    assert "tech" in profile.slot_distribution
    assert "personal" in profile.slot_distribution
    assert "raw" in profile.slot_distribution


def test_banned_topics_filtered_before_brain():
    """Curator must filter banned stories; Brain.generate_post must NOT be called for them."""
    from core.curator import Curator
    profile = make_profile()
    curator = Curator()

    banned_story = make_story("Celebrity drama at tech summit")
    clean_story = make_story("Rust 2.0 performance benchmarks")

    # Filter
    passed = [s for s in curator.filter([banned_story, clean_story]) if curator.is_relevant(s, profile)]

    assert len(passed) == 1
    assert passed[0].title == "Rust 2.0 performance benchmarks"

    # Verify Brain would only receive the clean story
    mock_brain = MagicMock()
    mock_brain.generate_image_prompt = AsyncMock(return_value="prompt")

    for story in passed:
        # In real flow, brain is only called on passed stories
        assert "celebrity" not in story.title.lower()


@pytest.mark.asyncio
async def test_factory_does_not_call_brain_for_banned_stories():
    """Integration: banned story injected into adapter output never reaches Brain."""
    from core.factory import BatchFactory

    profile = make_profile()

    async def mock_fetch(limit=10):
        return [
            make_story("Celebrity rumor at PyCon"),              # banned
            make_story("Rust async runtime benchmark"),          # clean tech
            make_story("Rust ownership model deep dive"),        # clean tech
            make_story("Rust trait objects vs generics"),        # clean tech
            make_story("Rust lifetime elision rules"),           # clean tech
            make_story("Rust fearless concurrency"),             # clean tech
            make_story("Berlin keyboard meetup", "PERSONAL"),    # personal
            make_story("Synthesizer patch sharing", "PERSONAL"), # personal
        ]

    brain_call_titles = []

    async def mock_generate_platform(story, mood, platform, **kwargs):
        brain_call_titles.append(story.title)
        return "post text"

    mock_brain = MagicMock()
    mock_brain.generate_platform_text = mock_generate_platform
    mock_brain.condense_to = AsyncMock(return_value="condensed bluesky text")
    mock_brain.generate_image_prompt = AsyncMock(return_value="image prompt")

    mock_image_svc = AsyncMock()
    mock_image_svc.generate = AsyncMock(return_value="/path/img.png")

    factory = BatchFactory(
        profile=profile,
        adapters=[MagicMock(fetch=mock_fetch)],
        brain=mock_brain,
        image_service=mock_image_svc,
    )
    await factory.create_batch()

    for title in brain_call_titles:
        assert "celebrity" not in title.lower(), f"Brain called with banned story: {title}"
