from __future__ import annotations
from datetime import datetime, timezone
import aiosqlite
from config.schemas import Post, RawStory


class QueueService:
    def __init__(self, db_path: str = "queue.sqlite"):
        self.db_path = db_path

    async def init_db(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    slot_id TEXT UNIQUE NOT NULL,
                    profile TEXT NOT NULL,
                    raw_story_json TEXT NOT NULL,
                    refined_text TEXT NOT NULL,
                    mastodon_text TEXT,
                    bluesky_text TEXT,
                    image_prompt TEXT,
                    image_path TEXT,
                    scheduled_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING'
                )
            """)
            # Migrate existing DBs that don't yet have the platform text columns
            for col in ("mastodon_text", "bluesky_text"):
                try:
                    await db.execute(f"ALTER TABLE queue ADD COLUMN {col} TEXT")
                except aiosqlite.OperationalError:
                    pass  # column already exists
            await db.commit()

    async def enqueue(self, post: Post) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO queue (slot_id, profile, raw_story_json, refined_text, mastodon_text, bluesky_text, image_prompt, image_path, scheduled_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slot_id) DO UPDATE SET
                    status=excluded.status,
                    scheduled_at=excluded.scheduled_at,
                    refined_text=excluded.refined_text,
                    mastodon_text=excluded.mastodon_text,
                    bluesky_text=excluded.bluesky_text,
                    image_path=excluded.image_path
                """,
                (
                    post.slot_id,
                    post.profile,
                    post.raw_story.model_dump_json(),
                    post.refined_text,
                    post.mastodon_text,
                    post.bluesky_text,
                    post.image_prompt,
                    post.image_path,
                    post.scheduled_at.isoformat(),
                    post.status,
                ),
            )
            await db.commit()

    async def get_due_posts(self, now: datetime) -> list[Post]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM queue WHERE status = 'APPROVED' AND scheduled_at <= ?",
                (now.isoformat(),),
            ) as cursor:
                rows = await cursor.fetchall()
        return [self._row_to_post(row) for row in rows]

    async def update_status(self, slot_id: str, status: str) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE queue SET status = ? WHERE slot_id = ?",
                (status, slot_id),
            )
            await db.commit()

    async def get_due_posts_by_slot(self, slot_id: str) -> list[Post]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM queue WHERE slot_id = ?",
                (slot_id,),
            ) as cursor:
                rows = await cursor.fetchall()
        return [self._row_to_post(row) for row in rows]

    def _row_to_post(self, row) -> Post:
        raw_story = RawStory.model_validate_json(row["raw_story_json"])
        return Post(
            slot_id=row["slot_id"],
            profile=row["profile"],
            raw_story=raw_story,
            refined_text=row["refined_text"],
            mastodon_text=row["mastodon_text"],
            bluesky_text=row["bluesky_text"],
            image_prompt=row["image_prompt"],
            image_path=row["image_path"],
            scheduled_at=datetime.fromisoformat(row["scheduled_at"]),
            status=row["status"],
        )
