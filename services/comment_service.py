from __future__ import annotations
from datetime import datetime
import aiosqlite
from config.schemas import Comment, PendingReply


class CommentService:
    def __init__(self, db_path: str = "comments.sqlite"):
        self.db_path = db_path

    async def init_db(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS comments (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    comment_id     TEXT UNIQUE NOT NULL,
                    platform       TEXT NOT NULL,
                    post_slot_id   TEXT NOT NULL,
                    author_handle  TEXT NOT NULL,
                    content        TEXT NOT NULL,
                    bluesky_cid    TEXT,
                    fetched_at     TEXT NOT NULL,
                    in_reply_to_id TEXT NOT NULL
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS pending_replies (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    reply_id     TEXT UNIQUE NOT NULL,
                    comment_id   TEXT NOT NULL,
                    post_slot_id TEXT NOT NULL,
                    platform     TEXT NOT NULL,
                    reply_text   TEXT NOT NULL,
                    status       TEXT NOT NULL DEFAULT 'PENDING_APPROVAL',
                    created_at   TEXT NOT NULL
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS poll_state (
                    slot_id       TEXT PRIMARY KEY,
                    next_check_at TEXT NOT NULL
                )
            """)
            await db.commit()

    async def save_comment(self, comment: Comment) -> None:
        """INSERT OR IGNORE — idempotent on re-fetch."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """INSERT OR IGNORE INTO comments
                   (comment_id, platform, post_slot_id, author_handle, content, bluesky_cid, fetched_at, in_reply_to_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    comment.comment_id,
                    comment.platform,
                    comment.post_slot_id,
                    comment.author_handle,
                    comment.content,
                    comment.bluesky_cid,
                    comment.fetched_at.isoformat(),
                    comment.in_reply_to_id,
                ),
            )
            await db.commit()

    async def is_comment_known(self, comment_id: str) -> bool:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT 1 FROM comments WHERE comment_id = ?", (comment_id,)
            ) as cursor:
                row = await cursor.fetchone()
        return row is not None

    async def save_pending_reply(self, reply: PendingReply) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """INSERT OR IGNORE INTO pending_replies
                   (reply_id, comment_id, post_slot_id, platform, reply_text, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    reply.reply_id,
                    reply.comment_id,
                    reply.post_slot_id,
                    reply.platform,
                    reply.reply_text,
                    reply.status,
                    reply.created_at.isoformat(),
                ),
            )
            await db.commit()

    async def get_reply(self, reply_id: str) -> PendingReply | None:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM pending_replies WHERE reply_id = ?", (reply_id,)
            ) as cursor:
                row = await cursor.fetchone()
        if row is None:
            return None
        return PendingReply(
            reply_id=row["reply_id"],
            comment_id=row["comment_id"],
            post_slot_id=row["post_slot_id"],
            platform=row["platform"],
            reply_text=row["reply_text"],
            status=row["status"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    async def update_reply_status(self, reply_id: str, status: str) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE pending_replies SET status = ? WHERE reply_id = ?",
                (status, reply_id),
            )
            await db.commit()

    async def get_comment(self, comment_id: str) -> Comment | None:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM comments WHERE comment_id = ?", (comment_id,)
            ) as cursor:
                row = await cursor.fetchone()
        if row is None:
            return None
        return Comment(
            comment_id=row["comment_id"],
            platform=row["platform"],
            post_slot_id=row["post_slot_id"],
            author_handle=row["author_handle"],
            content=row["content"],
            bluesky_cid=row["bluesky_cid"],
            fetched_at=datetime.fromisoformat(row["fetched_at"]),
            in_reply_to_id=row["in_reply_to_id"],
        )

    async def get_slots_due_for_check(self, now: datetime) -> list[str]:
        """Return slot_ids where next_check_at <= now."""
        now_iso = now.isoformat()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT slot_id FROM poll_state WHERE next_check_at <= ?", (now_iso,)
            ) as cursor:
                rows = await cursor.fetchall()
        return [row["slot_id"] for row in rows]

    async def set_next_check_at(self, slot_id: str, dt: datetime) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """INSERT INTO poll_state (slot_id, next_check_at) VALUES (?, ?)
                   ON CONFLICT(slot_id) DO UPDATE SET next_check_at = excluded.next_check_at""",
                (slot_id, dt.isoformat()),
            )
            await db.commit()

    async def register_slot(self, slot_id: str, next_check_at: datetime) -> None:
        """Register a new slot for polling (INSERT OR IGNORE — won't reset existing schedule)."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT OR IGNORE INTO poll_state (slot_id, next_check_at) VALUES (?, ?)",
                (slot_id, next_check_at.isoformat()),
            )
            await db.commit()
