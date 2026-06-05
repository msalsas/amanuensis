"""Tests for services/memory_service.py — written before implementation (TDD)."""
import pytest
import pytest_asyncio
from datetime import datetime
from config.schemas import RawStory, Post


def make_post(slot_id: str) -> Post:
    story = RawStory(
        id=slot_id,
        title=f"Story {slot_id}",
        url=f"https://example.com/{slot_id}",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 12, 10, 0),
    )
    return Post(
        slot_id=slot_id,
        profile="alexa",
        raw_story=story,
        refined_text=f"Refined text for {slot_id}",
        image_prompt=f"Image prompt for {slot_id}",
        image_path=None,
        scheduled_at=datetime(2026, 4, 12, 9, 0),
        status="PENDING",
    )


@pytest.fixture
async def memory_service(tmp_path):
    from services.memory_service import MemoryService
    db_path = tmp_path / "memory.sqlite"
    svc = MemoryService(str(db_path))
    await svc.init_db()
    return svc


@pytest.mark.asyncio
async def test_get_recent_context_empty_db(memory_service):
    result = await memory_service.get_recent_context(n=5)
    assert result == ""


@pytest.mark.asyncio
async def test_save_and_get_recent_context(memory_service):
    posts = [make_post(f"slot_{i:03d}") for i in range(3)]
    for p in posts:
        await memory_service.save_post(p)
    result = await memory_service.get_recent_context(n=5)
    assert "slot_000" in result or "Story slot_000" in result


@pytest.mark.asyncio
async def test_get_recent_titles_returns_titles_only(memory_service):
    """Titles-only output: no slot IDs, no body text — just the source titles."""
    posts = [make_post(f"slot_{i:03d}") for i in range(3)]
    for p in posts:
        await memory_service.save_post(p)
    result = await memory_service.get_recent_titles(n=5)
    assert "Story slot_000" in result
    assert "Story slot_001" in result
    assert "Story slot_002" in result
    # Body text and slot IDs must NOT appear — that's the whole point
    assert "Refined text" not in result
    assert "slot_000:" not in result


@pytest.mark.asyncio
async def test_get_recent_titles_empty_db(memory_service):
    assert await memory_service.get_recent_titles(n=5) == ""


@pytest.mark.asyncio
async def test_get_recent_titles_respects_n(memory_service):
    posts = [make_post(f"slot_{i:03d}") for i in range(5)]
    for p in posts:
        await memory_service.save_post(p)
    result = await memory_service.get_recent_titles(n=2)
    lines = [line for line in result.splitlines() if line.strip()]
    assert len(lines) == 2
    # ORDER BY id DESC LIMIT 2 → the most recently inserted two
    assert "Story slot_004" in result
    assert "Story slot_003" in result


@pytest.mark.asyncio
async def test_get_recent_context_respects_n_limit(memory_service):
    posts = [make_post(f"slot_{i:03d}") for i in range(5)]
    for p in posts:
        await memory_service.save_post(p)
    result = await memory_service.get_recent_context(n=2)
    # Should only include last 2 entries
    lines = [line for line in result.strip().split("\n") if line]
    assert len(lines) <= 2


@pytest.mark.asyncio
async def test_mark_published_updates_record(memory_service):
    from config.schemas import PublishResult
    post = make_post("slot_pub")
    await memory_service.save_post(post)
    await memory_service.record_publish(
        "slot_pub",
        [PublishResult(platform="mastodon", platform_id="x", url="https://m/x")],
    )
    # Verify it doesn't raise and record is updated
    result = await memory_service.get_recent_context(n=10)
    assert "slot_pub" in result


@pytest.mark.asyncio
async def test_get_recent_context_returns_most_recent_first(memory_service):
    """Brain relies on most-recent posts appearing first in context."""
    posts = [make_post(f"slot_{i:03d}") for i in range(3)]
    for p in posts:
        await memory_service.save_post(p)

    result = await memory_service.get_recent_context(n=3)
    lines = [l for l in result.strip().split("\n") if l]
    # Most recent (slot_002) should appear before oldest (slot_000)
    assert lines[0].startswith("slot_002"), f"Expected newest first, got: {lines[0]}"
    assert lines[-1].startswith("slot_000"), f"Expected oldest last, got: {lines[-1]}"


@pytest.mark.asyncio
async def test_save_post_twice_no_error(memory_service):
    post = make_post("slot_dup")
    await memory_service.save_post(post)
    # Second save should overwrite or ignore gracefully
    await memory_service.save_post(post)
    result = await memory_service.get_recent_context(n=10)
    assert result.count("slot_dup") >= 1


@pytest.mark.asyncio
async def test_mark_published_stores_platform_ids(memory_service):
    from config.schemas import PublishResult
    post = make_post("slot_ids")
    await memory_service.save_post(post)
    await memory_service.record_publish(
        "slot_ids",
        [
            PublishResult(platform="mastodon", platform_id="111222333", url="https://m/x"),
            PublishResult(platform="bluesky", platform_id="at://did:plc:abc/app.bsky.feed.post/rkey",
                          url="https://bsky/x", cid="bafycid"),
        ],
    )
    posts = await memory_service.get_published_posts()
    row = next(p for p in posts if p["slot_id"] == "slot_ids")
    assert row["mastodon_post_id"] == "111222333"
    assert row["bluesky_post_uri"] == "at://did:plc:abc/app.bsky.feed.post/rkey"
    assert row["bluesky_post_cid"] == "bafycid"


@pytest.mark.asyncio
async def test_mark_published_partial_ids(memory_service):
    from config.schemas import PublishResult
    post = make_post("slot_partial")
    await memory_service.save_post(post)
    await memory_service.record_publish(
        "slot_partial",
        [PublishResult(platform="mastodon", platform_id="999", url="https://m/y")],
    )
    posts = await memory_service.get_published_posts()
    row = next(p for p in posts if p["slot_id"] == "slot_partial")
    assert row["mastodon_post_id"] == "999"
    assert row["bluesky_post_uri"] is None


@pytest.mark.asyncio
async def test_get_published_posts_excludes_unpublished(memory_service):
    from config.schemas import PublishResult
    published = make_post("slot_pub2")
    unpublished = make_post("slot_nopub")
    await memory_service.save_post(published)
    await memory_service.save_post(unpublished)
    await memory_service.record_publish(
        "slot_pub2",
        [PublishResult(platform="mastodon", platform_id="x", url="https://m/x")],
    )
    posts = await memory_service.get_published_posts()
    slot_ids = {p["slot_id"] for p in posts}
    assert "slot_pub2" in slot_ids
    assert "slot_nopub" not in slot_ids


@pytest.mark.asyncio
async def test_get_published_posts_empty_db(memory_service):
    posts = await memory_service.get_published_posts()
    assert posts == []


@pytest.mark.asyncio
async def test_get_published_posts_since_filters_old_rows(memory_service):
    """`since` filters out posts published before the cutoff."""
    from datetime import timedelta, timezone
    import aiosqlite

    old = make_post("slot_old")
    recent = make_post("slot_recent")
    await memory_service.save_post(old)
    await memory_service.save_post(recent)

    now = datetime(2026, 4, 17, 12, 0, tzinfo=timezone.utc)
    old_published_at = (now - timedelta(days=30)).isoformat()
    recent_published_at = (now - timedelta(days=3)).isoformat()

    # Bypass mark_published (which uses "now") to plant specific timestamps
    async with aiosqlite.connect(memory_service.db_path) as db:
        await db.execute("UPDATE posts SET published_at=? WHERE slot_id=?", (old_published_at, "slot_old"))
        await db.execute("UPDATE posts SET published_at=? WHERE slot_id=?", (recent_published_at, "slot_recent"))
        await db.commit()

    cutoff = now - timedelta(days=14)
    posts = await memory_service.get_published_posts(since=cutoff)
    slot_ids = {p["slot_id"] for p in posts}
    assert "slot_recent" in slot_ids
    assert "slot_old" not in slot_ids

    # Without `since`, both come back
    all_posts = await memory_service.get_published_posts()
    assert {p["slot_id"] for p in all_posts} == {"slot_old", "slot_recent"}
