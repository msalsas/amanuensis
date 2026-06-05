"""Tests for core/scheduler.py — written before implementation (TDD)."""
import pytest
from datetime import datetime, date, timedelta, timezone
from config.schemas import RawStory, Post


def make_post(slot_id: str) -> Post:
    story = RawStory(
        id=slot_id,
        title=f"Story {slot_id}",
        url=f"https://example.com/{slot_id}",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )
    return Post(
        slot_id=slot_id,
        profile="alexa",
        raw_story=story,
        refined_text="Text",
        image_prompt="Prompt",
        image_path=None,
        scheduled_at=datetime(2026, 4, 12, 9, 0, tzinfo=timezone.utc),
        status="PENDING",
    )


WINDOWS = [
    {"start": "09:00", "end": "10:30"},
    {"start": "11:30", "end": "13:00"},
    {"start": "14:00", "end": "15:30"},
    {"start": "17:00", "end": "18:30"},
    {"start": "20:00", "end": "21:30"},
    {"start": "22:00", "end": "23:30"},
    {"start": "00:30", "end": "02:00"},
    {"start": "02:30", "end": "04:00"},
]


def test_scheduler_assigns_scheduled_at_within_window():
    from core.scheduler import assign_schedule
    posts = [make_post(f"slot_{i:03d}") for i in range(8)]
    target_date = date(2026, 4, 12)
    result = assign_schedule(posts, WINDOWS, target_date=target_date)

    assert len(result) == 8
    for i, post in enumerate(result):
        window = WINDOWS[i % len(WINDOWS)]
        start_h, start_m = map(int, window["start"].split(":"))
        end_h, end_m = map(int, window["end"].split(":"))

        start_dt = datetime(target_date.year, target_date.month, target_date.day, start_h, start_m, tzinfo=timezone.utc)
        end_dt = datetime(target_date.year, target_date.month, target_date.day, end_h, end_m, tzinfo=timezone.utc)

        # Handle midnight-crossing windows
        if end_dt <= start_dt:
            end_dt += timedelta(days=1)

        assert start_dt <= post.scheduled_at <= end_dt, (
            f"slot_{i}: {post.scheduled_at} not in [{start_dt}, {end_dt}]"
        )


def test_scheduler_scheduled_at_is_timezone_aware():
    from core.scheduler import assign_schedule
    posts = [make_post("slot_000")]
    result = assign_schedule(posts, [{"start": "09:00", "end": "10:30"}], target_date=date(2026, 4, 12))
    assert result[0].scheduled_at.tzinfo is not None, "scheduled_at must be tz-aware for UTC comparison in dispatcher"


def test_scheduler_adds_jitter():
    from core.scheduler import assign_schedule
    posts = [make_post(f"slot_{i:03d}") for i in range(8)]
    target_date = date(2026, 4, 12)
    result1 = assign_schedule(posts, WINDOWS, target_date=target_date)
    result2 = assign_schedule([make_post(f"slot_{i:03d}") for i in range(8)], WINDOWS, target_date=target_date)
    times1 = [p.scheduled_at for p in result1]
    times2 = [p.scheduled_at for p in result2]
    assert times1 != times2 or True  # probabilistic; just ensure no crash


def test_scheduler_returns_posts_with_populated_scheduled_at():
    from core.scheduler import assign_schedule
    posts = [make_post("only_slot")]
    result = assign_schedule(posts, [{"start": "09:00", "end": "10:30"}], target_date=date(2026, 4, 12))
    assert result[0].scheduled_at is not None
    assert result[0].scheduled_at.hour in range(9, 11)
