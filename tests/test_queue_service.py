"""Tests for services/queue_service.py — written before implementation (TDD)."""
import pytest
from datetime import datetime, timedelta, timezone
from config.schemas import RawStory, Post


def make_post(slot_id: str, scheduled_at: datetime, status: str = "PENDING") -> Post:
    story = RawStory(
        id=slot_id,
        title=f"Story {slot_id}",
        url=f"https://example.com/{slot_id}",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 12),
    )
    return Post(
        slot_id=slot_id,
        profile="alexa",
        raw_story=story,
        refined_text="text",
        image_prompt="prompt",
        image_path=None,
        scheduled_at=scheduled_at,
        status=status,
    )


@pytest.fixture
async def queue_service(tmp_path):
    from services.queue_service import QueueService
    svc = QueueService(db_path=str(tmp_path / "queue.sqlite"))
    await svc.init_db()
    return svc


@pytest.mark.asyncio
async def test_enqueue_and_get_due_posts(queue_service):
    now = datetime(2026, 4, 12, 10, 0, tzinfo=timezone.utc)
    past = now - timedelta(minutes=5)
    future = now + timedelta(minutes=5)

    past_post = make_post("slot_past", past, "APPROVED")
    future_post = make_post("slot_future", future, "APPROVED")

    await queue_service.enqueue(past_post)
    await queue_service.enqueue(future_post)

    due = await queue_service.get_due_posts(now)
    assert len(due) == 1
    assert due[0].slot_id == "slot_past"


@pytest.mark.asyncio
async def test_get_due_posts_only_approved(queue_service):
    now = datetime(2026, 4, 12, 10, 0, tzinfo=timezone.utc)
    past = now - timedelta(minutes=5)

    pending_post = make_post("slot_pending", past, "PENDING")
    approved_post = make_post("slot_approved", past, "APPROVED")

    await queue_service.enqueue(pending_post)
    await queue_service.enqueue(approved_post)

    due = await queue_service.get_due_posts(now)
    assert len(due) == 1
    assert due[0].slot_id == "slot_approved"


@pytest.mark.asyncio
async def test_update_status(queue_service):
    now = datetime(2026, 4, 12, 10, 0, tzinfo=timezone.utc)
    past = now - timedelta(minutes=5)
    post = make_post("slot_upd", past, "APPROVED")
    await queue_service.enqueue(post)

    await queue_service.update_status("slot_upd", "PUBLISHED")
    due = await queue_service.get_due_posts(now)
    assert len(due) == 0  # no longer APPROVED


@pytest.mark.asyncio
async def test_get_due_posts_with_timezone_aware_datetimes(queue_service):
    """Real posts from scheduler have tz-aware scheduled_at — comparison must still work."""
    from datetime import timezone
    now = datetime(2026, 4, 12, 10, 0, tzinfo=timezone.utc)
    past = now - timedelta(minutes=5)
    future = now + timedelta(minutes=5)

    # Enqueue with tz-aware scheduled_at (as scheduler now produces)
    past_post = make_post("slot_tz_past", past, "APPROVED")
    future_post = make_post("slot_tz_future", future, "APPROVED")
    await queue_service.enqueue(past_post)
    await queue_service.enqueue(future_post)

    due = await queue_service.get_due_posts(now)
    assert len(due) == 1
    assert due[0].slot_id == "slot_tz_past"


@pytest.mark.asyncio
async def test_enqueue_idempotent(queue_service):
    now = datetime(2026, 4, 12, 10, 0, tzinfo=timezone.utc)
    post = make_post("slot_idem", now, "PENDING")
    await queue_service.enqueue(post)
    await queue_service.enqueue(post)  # should not raise
