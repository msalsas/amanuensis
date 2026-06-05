"""Seed a fake published post into memory.sqlite for local testing.

Lets you test main_reply_listener.py --inject-comment without a real
social media account. Safe to run multiple times (INSERT OR IGNORE).

Usage:
  venv/bin/python3 scripts/seed_published_post.py
  venv/bin/python3 scripts/seed_published_post.py --profile alexa
"""
from __future__ import annotations
import asyncio
import argparse
import uuid
from datetime import datetime, timezone

import aiosqlite


FAKE_POST_TEXT = (
    "Spent the weekend debugging a Rust borrow checker error that turned out "
    "to be a one-character fix. Ten hours for one ampersand. "
    "Berlin dev life, I guess. #rustlang #programming"
)


async def seed(profile: str) -> None:
    db_path = f"profiles/{profile}/memory.sqlite"
    slot_id = f"seed-{uuid.uuid4()}"
    now = datetime.now(timezone.utc).isoformat()

    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """INSERT OR IGNORE INTO posts
               (date, slot_id, source, raw_title, refined_text, published_at, mastodon_post_id)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                now[:10],
                slot_id,
                "seed",
                "Fake published post for testing",
                FAKE_POST_TEXT,
                now,
                None,  # no real Mastodon ID — use --inject-comment to test
            ),
        )
        await db.commit()

    print(f"Seeded slot_id={slot_id} into {db_path}")
    print("Now run:")
    print(
        f'  venv/bin/python3 main_reply_listener.py --dry-run --once '
        f'--inject-comment "Your post was great, how did you fix it?"'
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="alexa")
    args = p.parse_args()
    asyncio.run(seed(args.profile))


if __name__ == "__main__":
    main()
