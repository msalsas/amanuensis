#!/usr/bin/env python3
"""Manually enqueue a post to both Mastodon and Bluesky at a specified local time.

Usage:
    python manual_post.py --text "Your post text" --at 14:30
    python manual_post.py --text "..." --at 09:00 --tz Europe/Berlin --profile alexa
"""
import argparse
import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from config.schemas import Post, RawStory
from services.queue_service import QueueService

_PROJECT_ROOT = Path(__file__).parent

_MASTODON_LIMIT = 500
_BLUESKY_LIMIT = 300


def _fit(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    truncated = text[: limit - 1]
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated.rstrip() + "…"


def main() -> None:
    parser = argparse.ArgumentParser(description="Manually queue a post to both networks.")
    parser.add_argument("--text", required=True, help="Post text")
    parser.add_argument("--at", required=True, help="Scheduled time HH:MM (local time)")
    parser.add_argument("--tomorrow", action="store_true", help="Schedule for tomorrow instead of today")
    parser.add_argument("--profile", default="alexa", help="Profile slug (default: alexa)")
    parser.add_argument("--tz", default=None, help="IANA timezone (default: system local)")
    args = parser.parse_args()

    try:
        tz = ZoneInfo(args.tz) if args.tz else datetime.now().astimezone().tzinfo
    except ZoneInfoNotFoundError:
        parser.error(f"Unknown timezone: {args.tz}")

    try:
        hh, mm = map(int, args.at.split(":"))
    except ValueError:
        parser.error("--at must be HH:MM, e.g. 14:30")

    base = datetime.now(tz).date()
    if args.tomorrow:
        base += timedelta(days=1)
    local_dt = datetime(base.year, base.month, base.day, hh, mm, tzinfo=tz)
    scheduled_utc = local_dt.astimezone(timezone.utc)

    mastodon_text = _fit(args.text, _MASTODON_LIMIT)
    bluesky_text = _fit(args.text, _BLUESKY_LIMIT)

    if mastodon_text != args.text:
        print(f"[warn] Mastodon text truncated: {len(args.text)} → {len(mastodon_text)} chars")
    if bluesky_text != args.text:
        print(f"[warn] Bluesky text truncated: {len(args.text)} → {len(bluesky_text)} chars")

    slot_id = f"manual_{uuid.uuid4().hex[:8]}"
    post = Post(
        slot_id=slot_id,
        profile=args.profile,
        raw_story=RawStory(
            id=slot_id,
            title="(manual post)",
            url="",
            source="manual",
            category="PERSONAL",
            fetched_at=datetime.now(timezone.utc),
        ),
        refined_text=args.text,
        mastodon_text=mastodon_text,
        bluesky_text=bluesky_text,
        scheduled_at=scheduled_utc,
        status="APPROVED",
    )

    asyncio.run(_enqueue(post, args.profile))
    print(
        f"Queued [{slot_id}] for {local_dt.strftime('%H:%M')} local"
        f" ({scheduled_utc.strftime('%H:%M UTC')}) — status APPROVED"
    )


async def _enqueue(post: Post, profile: str) -> None:
    db_path = _PROJECT_ROOT / "profiles" / profile / "queue.sqlite"
    qs = QueueService(db_path=str(db_path))
    await qs.init_db()
    await qs.enqueue(post)


if __name__ == "__main__":
    main()
