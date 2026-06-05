"""Tests for config/schemas.py — written before implementation (TDD)."""
import pytest
from datetime import datetime
from pydantic import ValidationError


def test_raw_story_valid():
    from config.schemas import RawStory
    story = RawStory(
        id="abc123",
        title="Rust beats C++ in benchmarks",
        url="https://example.com/rust",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 12, 10, 0),
    )
    assert story.category == "TECH"
    assert story.source == "hn"


def test_raw_story_invalid_category():
    from config.schemas import RawStory
    with pytest.raises(ValidationError):
        RawStory(
            id="x",
            title="gossip",
            url="https://example.com",
            source="reddit",
            category="GOSSIP",  # invalid
            fetched_at=datetime(2026, 4, 12),
        )


def test_raw_story_missing_required_field():
    from config.schemas import RawStory
    with pytest.raises(ValidationError):
        RawStory(title="no url or id")


def test_post_valid():
    from config.schemas import RawStory, Post
    from datetime import datetime
    story = RawStory(
        id="s1",
        title="Test story",
        url="https://example.com",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 12),
    )
    post = Post(
        slot_id="slot_001",
        profile="alexa",
        raw_story=story,
        refined_text="Rust wins again.",
        image_prompt="A terminal with Rust code",
        image_path=None,
        scheduled_at=datetime(2026, 4, 12, 9, 15),
        status="PENDING",
    )
    assert post.status == "PENDING"
    assert post.profile == "alexa"


def test_post_invalid_status():
    from config.schemas import RawStory, Post
    story = RawStory(
        id="s2",
        title="T",
        url="https://x.com",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 12),
    )
    with pytest.raises(ValidationError):
        Post(
            slot_id="slot_002",
            profile="alexa",
            raw_story=story,
            refined_text="text",
            image_prompt="prompt",
            image_path=None,
            scheduled_at=datetime(2026, 4, 12, 9, 0),
            status="MAYBE",  # invalid
        )


def test_post_missing_required_field():
    from config.schemas import Post
    with pytest.raises(ValidationError):
        Post(slot_id="slot_003")  # missing most fields


def test_profile_config_valid():
    from config.schemas import ProfileConfig
    config = ProfileConfig(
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
    assert config.name == "AlexaPavlova"
    assert config.daily_slots == 8


def test_profile_config_missing_name():
    from config.schemas import ProfileConfig
    with pytest.raises(ValidationError):
        ProfileConfig(handle="@x")  # missing required fields


# ── Comment ────────────────────────────────────────────────────────────────────

def test_comment_valid():
    from config.schemas import Comment
    c = Comment(
        comment_id="mastodon:111222",
        platform="mastodon",
        post_slot_id="slot_001",
        author_handle="bob@fosstodon.org",
        content="Great post!",
        fetched_at=datetime(2026, 4, 12, 10, 0),
        in_reply_to_id="111000",
    )
    assert c.platform == "mastodon"
    assert c.bluesky_cid is None


def test_comment_invalid_platform():
    from config.schemas import Comment
    with pytest.raises(ValidationError):
        Comment(
            comment_id="twitter:123",
            platform="twitter",  # invalid
            post_slot_id="slot_001",
            author_handle="bob",
            content="Hi",
            fetched_at=datetime(2026, 4, 12),
            in_reply_to_id="100",
        )


def test_comment_bluesky_with_cid():
    from config.schemas import Comment
    c = Comment(
        comment_id="bluesky:at://did/post/abc",
        platform="bluesky",
        post_slot_id="slot_002",
        author_handle="alice.bsky.social",
        content="Love this take",
        bluesky_cid="bafycid123",
        fetched_at=datetime(2026, 4, 12),
        in_reply_to_id="at://did/post/root",
    )
    assert c.bluesky_cid == "bafycid123"


# ── PendingReply ───────────────────────────────────────────────────────────────

def test_pending_reply_valid():
    from config.schemas import PendingReply
    r = PendingReply(
        reply_id="uuid-123",
        comment_id="mastodon:111",
        post_slot_id="slot_001",
        platform="mastodon",
        reply_text="Thanks for the kind words.",
        created_at=datetime(2026, 4, 12, 10, 5),
    )
    assert r.status == "PENDING_APPROVAL"  # default


def test_pending_reply_invalid_status():
    from config.schemas import PendingReply
    with pytest.raises(ValidationError):
        PendingReply(
            reply_id="uuid-123",
            comment_id="mastodon:111",
            post_slot_id="slot_001",
            platform="mastodon",
            reply_text="text",
            status="UNKNOWN",  # invalid
            created_at=datetime(2026, 4, 12),
        )


def test_pending_reply_all_statuses_valid():
    from config.schemas import PendingReply
    for status in ("PENDING_APPROVAL", "APPROVED", "PUBLISHED", "FAILED", "CANCELLED"):
        r = PendingReply(
            reply_id=f"uuid-{status}",
            comment_id="mastodon:111",
            post_slot_id="slot_001",
            platform="bluesky",
            reply_text="text",
            status=status,
            created_at=datetime(2026, 4, 12),
        )
        assert r.status == status
