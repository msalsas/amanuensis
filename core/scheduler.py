from __future__ import annotations
import random
from datetime import datetime, date, timedelta, timezone
from config.schemas import Post


def _slot_time(window: dict[str, str], target_date: date) -> datetime:
    """Return a random UTC datetime within a single window on target_date."""
    start_h, start_m = map(int, window["start"].split(":"))
    end_h, end_m = map(int, window["end"].split(":"))

    start_dt = datetime(
        target_date.year, target_date.month, target_date.day,
        start_h, start_m, tzinfo=timezone.utc,
    )
    end_dt = datetime(
        target_date.year, target_date.month, target_date.day,
        end_h, end_m, tzinfo=timezone.utc,
    )

    if end_dt <= start_dt:
        end_dt += timedelta(days=1)

    jitter = random.randint(0, int((end_dt - start_dt).total_seconds()))
    return start_dt + timedelta(seconds=jitter)


def generate_schedule_times(
    n: int,
    windows: list[dict[str, str]],
    target_date: date | None = None,
) -> list[datetime]:
    """Return n scheduled datetimes (one per slot) without needing Post objects."""
    if target_date is None:
        target_date = date.today()
    return [_slot_time(windows[i % len(windows)], target_date) for i in range(n)]


def assign_schedule(
    posts: list[Post],
    windows: list[dict[str, str]],
    target_date: date | None = None,
) -> list[Post]:
    """Assign a random UTC datetime within each window to each post.

    Windows are interpreted as UTC times so the dispatcher comparison
    (which uses datetime.now(tz=timezone.utc)) is always consistent.

    target_date defaults to date.today() (local day, not UTC day) on purpose:
    for evening/late-night batches in positive-UTC-offset zones, using the
    local day keeps early-morning UTC windows in the future. Switching to
    the UTC day would backfill those slots into the past and the dispatcher
    would publish them immediately on restart.
    """
    if target_date is None:
        target_date = date.today()
    times = generate_schedule_times(len(posts), windows, target_date)
    return [post.model_copy(update={"scheduled_at": t}) for post, t in zip(posts, times)]
