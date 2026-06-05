"""Tests for Curator.score() — persona-fit + popularity ranking."""
from datetime import datetime, timedelta, timezone

import pytest

from config.schemas import ProfileConfig, RawStory
from core.curator import Curator


def _story(title: str, *, points: int = 0, age_h: float = 0.0, source: str = "hn") -> RawStory:
    return RawStory(
        id=f"id_{title[:8]}",
        title=title,
        url=f"https://example.com/{title.replace(' ', '-').lower()}",
        source=source,
        category="TECH",
        fetched_at=datetime.now(tz=timezone.utc) - timedelta(hours=age_h),
        points=points,
    )


def _profile(interests: list[str] = None, angles: list[str] = None) -> ProfileConfig:
    return ProfileConfig(
        name="Test",
        handle="@test",
        location="Berlin",
        lora={"name": "x", "trigger_word": "x", "weight": 0.1},
        image_dimensions="1024x1024",
        system_prompt_template="system_prompt.j2",
        mood_templates={"tech": "t.j2", "personal": "p.j2", "raw": "r.j2"},
        banned_topics=[],
        daily_slots=8,
        slot_distribution={"tech": 5, "personal": 2, "raw": 1},
        posting_windows=[{"start": "09:00", "end": "10:30"}],
        interests=interests or [],
        angles=angles or [],
    )


def test_score_zero_when_no_signal():
    curator = Curator()
    profile = _profile()
    story = _story("a quiet day", points=0, age_h=0)
    assert curator.score(story, profile) == 0.0


def test_score_rewards_source_popularity():
    curator = Curator()
    profile = _profile()
    low = _story("low", points=10)
    high = _story("high", points=300)
    assert curator.score(high, profile) > curator.score(low, profile)


def test_score_caps_extreme_popularity():
    curator = Curator()
    profile = _profile()
    huge = _story("huge", points=5000)
    capped = _story("capped", points=500)
    # Cap is 10.0, so a 5000-pt and 500-pt story should both clip to it.
    assert curator.score(huge, profile) == curator.score(capped, profile) == 10.0


def test_score_rewards_interest_match():
    curator = Curator()
    profile = _profile(interests=["rust", "kubernetes"])
    matched = _story("Rust borrow checker improvements")
    unmatched = _story("Excel pivot tables for dashboards")
    diff = curator.score(matched, profile) - curator.score(unmatched, profile)
    assert diff == 2.0


def test_score_rewards_angle_match_more_than_interest():
    curator = Curator()
    profile = _profile(interests=["rust"], angles=["rust"])
    story = _story("Rust release notes")
    # Both interest (+2) and angle (+3) match → +5
    assert curator.score(story, profile) == 5.0


def test_score_penalizes_stale_stories():
    curator = Curator()
    profile = _profile()
    fresh = _story("breaking news", age_h=1)
    stale = _story("breaking news", age_h=48)
    assert curator.score(fresh, profile) > curator.score(stale, profile)


def test_score_freshness_grace_window():
    curator = Curator()
    profile = _profile()
    new = _story("a", age_h=0)
    twelve_h = _story("a", age_h=12)
    # Within the 12h grace window, freshness penalty is zero.
    assert curator.score(new, profile) == pytest.approx(curator.score(twelve_h, profile), abs=1e-6)


def test_score_combines_signals():
    curator = Curator()
    profile = _profile(interests=["rust"], angles=["aws outage"])
    story = _story("AWS outage breaks rust crates.io", points=200, age_h=2)
    # popularity 200/50 = 4.0
    # interest "rust" hits → 2.0
    # angle "aws outage" hits → 3.0
    # within freshness grace → 0
    assert curator.score(story, profile) == 9.0


def test_factory_picks_higher_scored_story_first():
    """Sanity check: the sort order surfaces the best candidate to slot 0."""
    curator = Curator()
    profile = _profile(interests=["rust"], angles=["aws outage"])
    pool = [
        _story("Generic JavaScript tutorial", points=10),
        _story("AWS outage breaks rust crates.io", points=200),
        _story("Recipe for sourdough", points=50),
    ]
    pool.sort(key=lambda s: curator.score(s, profile), reverse=True)
    assert pool[0].title == "AWS outage breaks rust crates.io"
