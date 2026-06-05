"""Tests for services/comment_service.py"""
import pytest
from datetime import datetime, timezone, timedelta
from config.schemas import Comment, PendingReply


def make_comment(comment_id: str = "mastodon:111", post_slot_id: str = "slot_001") -> Comment:
    return Comment(
        comment_id=comment_id,
        platform="mastodon",
        post_slot_id=post_slot_id,
        author_handle="bob@fosstodon.org",
        content="Great post about Rust!",
        fetched_at=datetime(2026, 4, 12, 10, 0, tzinfo=timezone.utc),
        in_reply_to_id="111222333",
    )


def make_reply(reply_id: str = "reply-uuid-1", comment_id: str = "mastodon:111") -> PendingReply:
    return PendingReply(
        reply_id=reply_id,
        comment_id=comment_id,
        post_slot_id="slot_001",
        platform="mastodon",
        reply_text="Thanks. Rust is just correct.",
        created_at=datetime(2026, 4, 12, 10, 5, tzinfo=timezone.utc),
    )


@pytest.fixture
async def svc(tmp_path):
    from services.comment_service import CommentService
    s = CommentService(str(tmp_path / "comments.sqlite"))
    await s.init_db()
    return s


@pytest.mark.asyncio
async def test_save_comment_and_is_known(svc):
    comment = make_comment()
    assert not await svc.is_comment_known(comment.comment_id)
    await svc.save_comment(comment)
    assert await svc.is_comment_known(comment.comment_id)


@pytest.mark.asyncio
async def test_save_comment_idempotent(svc):
    comment = make_comment()
    await svc.save_comment(comment)
    # Second save must not raise
    await svc.save_comment(comment)
    assert await svc.is_comment_known(comment.comment_id)


@pytest.mark.asyncio
async def test_save_and_get_reply(svc):
    reply = make_reply()
    await svc.save_pending_reply(reply)
    fetched = await svc.get_reply(reply.reply_id)
    assert fetched is not None
    assert fetched.reply_text == "Thanks. Rust is just correct."
    assert fetched.status == "PENDING_APPROVAL"


@pytest.mark.asyncio
async def test_get_reply_returns_none_for_unknown(svc):
    result = await svc.get_reply("nonexistent-uuid")
    assert result is None


@pytest.mark.asyncio
async def test_update_reply_status(svc):
    reply = make_reply()
    await svc.save_pending_reply(reply)
    await svc.update_reply_status(reply.reply_id, "PUBLISHED")
    fetched = await svc.get_reply(reply.reply_id)
    assert fetched.status == "PUBLISHED"


@pytest.mark.asyncio
async def test_get_comment(svc):
    comment = make_comment()
    await svc.save_comment(comment)
    fetched = await svc.get_comment(comment.comment_id)
    assert fetched is not None
    assert fetched.author_handle == "bob@fosstodon.org"
    assert fetched.platform == "mastodon"


@pytest.mark.asyncio
async def test_get_comment_returns_none_for_unknown(svc):
    result = await svc.get_comment("mastodon:nonexistent")
    assert result is None


@pytest.mark.asyncio
async def test_get_slots_due_for_check_empty(svc):
    now = datetime.now(timezone.utc)
    due = await svc.get_slots_due_for_check(now)
    assert due == []


@pytest.mark.asyncio
async def test_get_slots_due_for_check_returns_overdue(svc):
    now = datetime.now(timezone.utc)
    past = now - timedelta(hours=1)
    await svc.set_next_check_at("slot_001", past)
    due = await svc.get_slots_due_for_check(now)
    assert "slot_001" in due


@pytest.mark.asyncio
async def test_get_slots_due_for_check_excludes_future(svc):
    now = datetime.now(timezone.utc)
    future = now + timedelta(hours=1)
    await svc.set_next_check_at("slot_002", future)
    due = await svc.get_slots_due_for_check(now)
    assert "slot_002" not in due


@pytest.mark.asyncio
async def test_set_next_check_at_upserts(svc):
    now = datetime.now(timezone.utc)
    t1 = now - timedelta(hours=2)
    t2 = now + timedelta(hours=2)
    await svc.set_next_check_at("slot_x", t1)
    assert "slot_x" in await svc.get_slots_due_for_check(now)
    # Update to future — should no longer be due
    await svc.set_next_check_at("slot_x", t2)
    assert "slot_x" not in await svc.get_slots_due_for_check(now)


@pytest.mark.asyncio
async def test_register_slot_does_not_overwrite_existing(svc):
    now = datetime.now(timezone.utc)
    past = now - timedelta(hours=1)
    future = now + timedelta(hours=1)
    # Register initially with past time (slot is due)
    await svc.set_next_check_at("slot_y", past)
    # register_slot should be INSERT OR IGNORE — must not reset to future
    await svc.register_slot("slot_y", future)
    due = await svc.get_slots_due_for_check(now)
    assert "slot_y" in due  # still due because first registration was kept
