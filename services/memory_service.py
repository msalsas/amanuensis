from __future__ import annotations
from datetime import datetime, timezone
import aiosqlite
from config.schemas import Post, PublishResult


class PublishStatus:
    """Enum-like class for publish status values."""

    NEVER_PUBLISHED = "NEVER_PUBLISHED"
    PUBLISHED = "PUBLISHED"


class MemoryService:
    def __init__(self, db_path: str):
        self.db_path = db_path

    async def init_db(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS posts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    slot_id TEXT UNIQUE NOT NULL,
                    source TEXT NOT NULL,
                    raw_title TEXT NOT NULL,
                    refined_text TEXT NOT NULL,
                    image_path TEXT,
                    published_at TEXT,
                    mastodon_post_id TEXT,
                    bluesky_post_uri TEXT,
                    bluesky_post_cid TEXT
                )
            """)
            # Safe migrations — no-op if columns already exist
            for col in ("mastodon_post_id", "bluesky_post_uri", "bluesky_post_cid"):
                try:
                    await db.execute(f"ALTER TABLE posts ADD COLUMN {col} TEXT")
                except Exception:
                    pass
            for col, decl in (
                ("validation_attempts", "INTEGER DEFAULT 0"),
                ("validator_skipped", "INTEGER DEFAULT 0"),
            ):
                try:
                    await db.execute(f"ALTER TABLE posts ADD COLUMN {col} {decl}")
                except Exception:
                    pass
            await db.commit()

    async def is_published(self, slot_id: str) -> bool:
        """Check if a post has already been published (prevents duplicate publishes on retry)."""
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT published_at FROM posts WHERE slot_id = ? AND published_at IS NOT NULL",
                (slot_id,),
            ) as cursor:
                row = await cursor.fetchone()
        return row is not None

    async def get_publish_status(self, slot_id: str) -> str:
        """Return the publish status for a slot.

        Returns PublishStatus.NEVER_PUBLISHED if the slot doesn't exist or has no published_at.
        Returns PublishStatus.PUBLISHED if published_at is set.
        """
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT published_at FROM posts WHERE slot_id = ?", (slot_id,),
            ) as cursor:
                row = await cursor.fetchone()
        if row is None or row["published_at"] is None:
            return PublishStatus.NEVER_PUBLISHED
        return PublishStatus.PUBLISHED

    async def record_publish(self, slot_id: str, results: list[PublishResult]) -> None:
        """Record publish metadata from all successful publishers."""
        mastodon_id = None
        bluesky_uri = None
        bluesky_cid = None
        for r in results:
            if r.platform == "mastodon":
                mastodon_id = r.platform_id
            elif r.platform == "bluesky":
                bluesky_uri = r.platform_id
                bluesky_cid = r.cid

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """UPDATE posts SET
                    published_at = ?,
                    mastodon_post_id = COALESCE(mastodon_post_id, ?),
                    bluesky_post_uri = COALESCE(bluesky_post_uri, ?),
                    bluesky_post_cid = COALESCE(bluesky_post_cid, ?)
                WHERE slot_id = ?""",
                (datetime.now(timezone.utc).isoformat(), mastodon_id, bluesky_uri, bluesky_cid, slot_id),
            )
            await db.commit()

    async def record_validation(
        self, slot_id: str, attempts: int, skipped: bool
    ) -> None:
        """Update validator metrics for a slot. Safe to call before save_post —
        uses INSERT to create a stub row keyed on slot_id with NULL fields."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """UPDATE posts SET
                    validation_attempts = ?,
                    validator_skipped = ?
                WHERE slot_id = ?""",
                (attempts, 1 if skipped else 0, slot_id),
            )
            await db.commit()

    async def save_post(self, post: Post) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO posts (date, slot_id, source, raw_title, refined_text, image_path)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(slot_id) DO UPDATE SET
                    refined_text=excluded.refined_text,
                    image_path=excluded.image_path
                """,
                (
                    post.scheduled_at.date().isoformat(),
                    post.slot_id,
                    post.raw_story.source,
                    post.raw_story.title,
                    post.refined_text,
                    post.image_path,
                ),
            )
            await db.commit()

    async def get_published_posts(self, since: datetime | None = None) -> list[dict]:
        """Return published posts with their platform IDs.

        If `since` is given, only return posts published on or after that instant.
        `published_at` is stored as ISO-8601; SQLite string comparison matches chronological order.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            if since is not None:
                query = """SELECT slot_id, refined_text, mastodon_post_id, bluesky_post_uri, bluesky_post_cid
                           FROM posts WHERE published_at IS NOT NULL AND published_at >= ?"""
                params: tuple = (since.isoformat(),)
            else:
                query = """SELECT slot_id, refined_text, mastodon_post_id, bluesky_post_uri, bluesky_post_cid
                           FROM posts WHERE published_at IS NOT NULL"""
                params = ()
            async with db.execute(query, params) as cursor:
                rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def get_recent_raw_titles(self, n: int = 30) -> list[str]:
        """Return raw story titles from the last n external posts, for cross-batch deduplication.

        Excludes internal (RAW/nightlife) posts — they share generic titles like
        'Raw thought' that would incorrectly block all future RAW slots.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT raw_title FROM posts WHERE source != 'internal' ORDER BY id DESC LIMIT ?", (n,)
            ) as cursor:
                rows = await cursor.fetchall()
        return [row["raw_title"] for row in rows]

    async def get_recent_titles(self, n: int = 15) -> str:
        """Return titles of the last n posts as a bulleted list, for topic dedup.

        Used in prompt injection. Returns titles only — not bodies — so the model
        sees what topics have been covered without being tempted to pattern-match
        the prior posts' style and fabricate similar specifics.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT raw_title FROM posts ORDER BY id DESC LIMIT ?", (n,),
            ) as cursor:
                rows = await cursor.fetchall()
        if not rows:
            return ""
        return "\n".join(f"- {row['raw_title']}" for row in rows)

    async def get_recent_context(self, n: int = 5) -> str:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT slot_id, raw_title, refined_text FROM posts ORDER BY id DESC LIMIT ?",
                (n,),
            ) as cursor:
                rows = await cursor.fetchall()
        if not rows:
            return ""
        lines = [f"{row['slot_id']}: {row['raw_title']} — {row['refined_text']}" for row in rows]
        return "\n".join(lines)

