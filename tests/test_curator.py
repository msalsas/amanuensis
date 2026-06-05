"""Tests for core/curator.py — written before implementation (TDD)."""
import pytest
from datetime import datetime
from config.schemas import RawStory, ProfileConfig


def make_story(id: str, title: str, url: str, category="TECH") -> RawStory:
    return RawStory(
        id=id,
        title=title,
        url=url,
        source="hn",
        category=category,
        fetched_at=datetime(2026, 4, 12),
    )


def make_profile(banned: list[str]) -> ProfileConfig:
    return ProfileConfig(
        name="Test",
        handle="@test",
        location="Berlin",
        lora={"name": "x", "trigger_word": "x", "weight": 0.1},
        image_dimensions="1024x1024",
        system_prompt_template="system_prompt.j2",
        mood_templates={"tech": "t.j2", "personal": "p.j2", "raw": "r.j2"},
        banned_topics=banned,
        daily_slots=8,
        slot_distribution={"tech": 5, "personal": 2, "raw": 1},
        posting_windows=[{"start": "09:00", "end": "10:30"}],
    )


def test_filter_removes_duplicates_by_url():
    from core.curator import Curator
    curator = Curator()
    stories = [
        make_story("a", "Rust wins", "https://example.com/rust"),
        make_story("b", "Rust wins again", "https://example.com/rust"),  # same URL
        make_story("c", "Different story", "https://example.com/other"),
    ]
    result = curator.filter(stories)
    assert len(result) == 2
    urls = [s.url for s in result]
    assert "https://example.com/rust" in urls
    assert "https://example.com/other" in urls


def test_filter_removes_duplicates_by_title():
    from core.curator import Curator
    curator = Curator()
    stories = [
        make_story("a", "Same Title", "https://example.com/1"),
        make_story("b", "Same Title", "https://example.com/2"),  # same title
    ]
    result = curator.filter(stories)
    assert len(result) == 1


def test_filter_is_idempotent_across_calls():
    from core.curator import Curator
    curator = Curator()
    story = make_story("a", "Rust wins", "https://example.com/rust")
    result1 = curator.filter([story])
    result2 = curator.filter([story])  # already seen
    assert len(result1) == 1
    assert len(result2) == 0


def test_is_relevant_accepts_clean_story():
    from core.curator import Curator
    curator = Curator()
    profile = make_profile(banned=["celebrity", "gossip"])
    story = make_story("a", "Rust beats C in benchmarks", "https://example.com/rust")
    assert curator.is_relevant(story, profile) is True


def test_is_relevant_rejects_banned_topic_in_title():
    from core.curator import Curator
    curator = Curator()
    profile = make_profile(banned=["celebrity", "gossip"])
    story = make_story("a", "Celebrity drama unfolds", "https://example.com/celeb")
    assert curator.is_relevant(story, profile) is False


def test_is_relevant_rejects_banned_topic_case_insensitive():
    from core.curator import Curator
    curator = Curator()
    profile = make_profile(banned=["sports"])
    story = make_story("a", "SPORTS update: football", "https://example.com/sports")
    assert curator.is_relevant(story, profile) is False


def test_is_relevant_rejects_banned_topic_in_url():
    from core.curator import Curator
    curator = Curator()
    profile = make_profile(banned=["entertainment"])
    story = make_story("a", "Totally fine title", "https://entertainment.example.com/movie")
    assert curator.is_relevant(story, profile) is False


def test_filter_empty_list():
    from core.curator import Curator
    curator = Curator()
    assert curator.filter([]) == []


def test_seed_excludes_previously_published_titles():
    from core.curator import Curator
    curator = Curator()
    curator.seed(["Rust wins", "Python is slow"])
    stories = [
        make_story("a", "Rust wins", "https://example.com/rust"),       # seen yesterday
        make_story("b", "Python is slow", "https://example.com/py"),    # seen yesterday
        make_story("c", "New story today", "https://example.com/new"),  # fresh
    ]
    result = curator.filter(stories)
    assert len(result) == 1
    assert result[0].id == "c"


def test_seed_with_raw_thought_does_not_block_raw_slots():
    """RAW slots all share the title 'Raw thought' — seeding it must not block them."""
    from core.curator import Curator
    curator = Curator()
    # Simulates what would happen if internal titles leaked into the seed
    curator.seed(["Rust wins"])  # only external titles seeded, NOT "Raw thought"
    raw_story = make_story("r", "Raw thought", "https://example.com")
    result = curator.filter([raw_story])
    assert len(result) == 1


def test_is_engageable_drops_ask_hn_titles():
    """Ask HN threads make the persona punch down at askers — drop them."""
    from core.curator import Curator
    curator = Curator()
    story = RawStory(
        id="hn_ask", title="Ask HN: best way to learn Rust?",
        url="https://news.ycombinator.com/item?id=1", source="hn",
        category="TECH", fetched_at=datetime(2026, 4, 12), points=200,
    )
    assert curator.is_engageable(story) is False


def test_is_engageable_drops_question_titles():
    """Question-shaped titles trigger punch-down failures regardless of source."""
    from core.curator import Curator
    curator = Curator()
    story = make_story("a", "Was Back-to-Office Enforced?", "https://news.ycombinator.com/item?id=2")
    # Need realistic points so this isn't dropped by the low-engagement check instead
    story = story.model_copy(update={"points": 200})
    assert curator.is_engageable(story) is False


def test_is_engageable_drops_low_engagement_hn():
    """HN threads with score < 50 are typically thin — drop them."""
    from core.curator import Curator
    curator = Curator()
    story = RawStory(
        id="hn_thin", title="Some thought I had",
        url="https://news.ycombinator.com/item?id=3", source="hn",
        category="TECH", fetched_at=datetime(2026, 4, 12), points=2,
    )
    assert curator.is_engageable(story) is False


def test_is_engageable_accepts_high_engagement_hn():
    """HN threads with real engagement have substance to react to."""
    from core.curator import Curator
    curator = Curator()
    story = RawStory(
        id="hn_busy", title="New compiler optimization lands in LLVM",
        url="https://news.ycombinator.com/item?id=4", source="hn",
        category="TECH", fetched_at=datetime(2026, 4, 12), points=300,
    )
    assert curator.is_engageable(story) is True


def test_is_engageable_accepts_non_hn_regardless_of_points():
    """Blog posts and news articles have bodies — points are an HN-specific signal."""
    from core.curator import Curator
    curator = Curator()
    story = RawStory(
        id="blog", title="A deep dive into Rust borrow checker internals",
        url="https://example.com/rust-internals", source="lobsters",
        category="TECH", fetched_at=datetime(2026, 4, 12), points=0,
    )
    assert curator.is_engageable(story) is True


def test_is_engageable_drops_mastodon_urls():
    """Mastodon posts are JS-rendered SPAs — lxml extracts nothing."""
    from core.curator import Curator
    curator = Curator()
    story = RawStory(
        id="m", title="Hardware Attestation as Monopoly Enabler",
        url="https://grapheneos.social/@GrapheneOS/12345", source="hn",
        category="TECH", fetched_at=datetime(2026, 4, 12), points=500,
    )
    assert curator.is_engageable(story) is False


def test_is_engageable_drops_paywalled_news():
    """Paywalled news sites return 403 to scrapers."""
    from core.curator import Curator
    curator = Curator()
    story = RawStory(
        id="nyt", title="AI note takers are making lawyers nervous",
        url="https://www.nytimes.com/2026/05/09/business/dealbook/ai-notetakers.html",
        source="hn", category="TECH", fetched_at=datetime(2026, 4, 12), points=500,
    )
    assert curator.is_engageable(story) is False
