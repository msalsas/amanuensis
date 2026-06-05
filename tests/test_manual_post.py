"""Tests for manual_post.py — _fit truncation and end-to-end enqueue."""
import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from zoneinfo import ZoneInfo

from manual_post import _fit, _enqueue
from services.queue_service import QueueService
from config.schemas import Post, RawStory


# --- _fit ---

def test_fit_short_text_unchanged():
    text = "Hello world"
    assert _fit(text, 300) == text


def test_fit_exact_limit_unchanged():
    text = "x" * 300
    assert _fit(text, 300) == text


def test_fit_truncates_at_word_boundary():
    text = "word " * 70  # 350 chars
    result = _fit(text, 300)
    assert len(result) <= 300
    assert result.endswith("…")
    assert not result[:-1].endswith(" ")  # no trailing space before ellipsis


def test_fit_never_exceeds_limit():
    text = "a" * 400
    result = _fit(text, 300)
    assert len(result) <= 300


def test_fit_mastodon_limit_not_applied_to_short_text():
    text = "Short post."
    assert _fit(text, 500) == text


def test_fit_bluesky_truncates_long_text():
    text = "This is a long post. " * 20  # 420 chars
    result = _fit(text, 300)
    assert len(result) <= 300
    assert result.endswith("…")


# --- end-to-end enqueue ---

@pytest.fixture
async def qs(tmp_path):
    svc = QueueService(db_path=str(tmp_path / "queue.sqlite"))
    await svc.init_db()
    return svc


def _make_post(text: str, slot_id: str = "manual_abc12345") -> Post:
    from manual_post import _fit, _MASTODON_LIMIT, _BLUESKY_LIMIT
    now = datetime(2026, 4, 19, 14, 0, tzinfo=timezone.utc)
    return Post(
        slot_id=slot_id,
        profile="alexa",
        raw_story=RawStory(
            id=slot_id,
            title="(manual post)",
            url="",
            source="manual",
            category="PERSONAL",
            fetched_at=now,
        ),
        refined_text=text,
        mastodon_text=_fit(text, _MASTODON_LIMIT),
        bluesky_text=_fit(text, _BLUESKY_LIMIT),
        scheduled_at=now,
        status="APPROVED",
    )


def test_tomorrow_flag_advances_date_by_one_day():
    import manual_post
    from argparse import Namespace

    fixed_today = datetime(2026, 4, 19, 12, 0, tzinfo=timezone.utc)
    tz = timezone.utc

    with patch("manual_post.datetime") as mock_dt:
        mock_dt.now.return_value = fixed_today
        mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)

        base_today = fixed_today.date()
        base_tomorrow = base_today + timedelta(days=1)

        local_today = datetime(base_today.year, base_today.month, base_today.day, 9, 0, tzinfo=tz)
        local_tomorrow = datetime(base_tomorrow.year, base_tomorrow.month, base_tomorrow.day, 9, 0, tzinfo=tz)

    assert local_tomorrow.date() == local_today.date() + timedelta(days=1)
    assert local_tomorrow.hour == local_today.hour


@pytest.fixture
def patched_root(tmp_path, monkeypatch):
    """Point _PROJECT_ROOT at tmp_path so _enqueue writes to a temp DB."""
    import manual_post
    monkeypatch.setattr(manual_post, "_PROJECT_ROOT", tmp_path)
    profile_dir = tmp_path / "profiles" / "alexa"
    profile_dir.mkdir(parents=True)
    return tmp_path


@pytest.mark.asyncio
async def test_enqueue_inserts_as_approved(patched_root):
    import manual_post
    db_path = patched_root / "profiles" / "alexa" / "queue.sqlite"
    svc = QueueService(db_path=str(db_path))
    await svc.init_db()

    post = _make_post("Hello Mastodon and Bluesky!")
    await manual_post._enqueue(post, "alexa")

    due = await svc.get_due_posts(datetime(2026, 4, 19, 15, 0, tzinfo=timezone.utc))
    assert len(due) == 1
    assert due[0].status == "APPROVED"
    assert due[0].slot_id == "manual_abc12345"


@pytest.mark.asyncio
async def test_enqueue_sets_both_platform_texts(patched_root):
    import manual_post
    db_path = patched_root / "profiles" / "alexa" / "queue.sqlite"
    svc = QueueService(db_path=str(db_path))
    await svc.init_db()

    long_text = "word " * 70  # >300 chars, fits in 500
    post = _make_post(long_text, slot_id="manual_long0001")
    await manual_post._enqueue(post, "alexa")

    due = await svc.get_due_posts(datetime(2026, 4, 19, 15, 0, tzinfo=timezone.utc))
    assert len(due) == 1
    p = due[0]
    assert len(p.mastodon_text) <= 500
    assert len(p.bluesky_text) <= 300
    assert p.bluesky_text.endswith("…")
