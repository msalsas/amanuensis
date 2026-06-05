from __future__ import annotations
from datetime import datetime, timezone
import httpx
from config.schemas import Comment

BSKY_BASE = "https://bsky.social/xrpc"


class BlueskyCommentFetcher:
    def __init__(self, handle: str, app_password: str):
        self.handle = handle
        self.app_password = app_password

    async def _create_session(self) -> dict:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{BSKY_BASE}/com.atproto.server.createSession",
                json={"identifier": self.handle, "password": self.app_password},
            )
            resp.raise_for_status()
        return resp.json()

    async def fetch_replies(self, post_uri: str, post_slot_id: str) -> list[Comment]:
        """Fetch every reply in the thread under `post_uri`, including
        replies-to-replies. Skips Alexa's own posts so her replies aren't
        re-ingested as fresh comments. `in_reply_to_id` is set to `post_uri`
        (the thread root) for every collected reply, matching Mastodon
        behavior and the contract reply_context_builder expects."""
        session = await self._create_session()
        jwt = session["accessJwt"]

        async with httpx.AsyncClient(timeout=30.0) as client:
            thread_resp = await client.get(
                f"{BSKY_BASE}/app.bsky.feed.getPostThread",
                headers={"Authorization": f"Bearer {jwt}"},
                params={"uri": post_uri, "depth": 6},
            )
            thread_resp.raise_for_status()

        data = thread_resp.json()
        thread = data.get("thread", {})
        now = datetime.now(timezone.utc)
        comments: list[Comment] = []

        def walk(node: dict) -> None:
            for reply_wrapper in node.get("replies", []) or []:
                post = reply_wrapper.get("post", {})
                author = post.get("author", {})
                record = post.get("record", {})
                content = (record.get("text") or "").strip()
                if content and author.get("handle") != self.handle:
                    comments.append(Comment(
                        comment_id=f"bluesky:{post['uri']}",
                        platform="bluesky",
                        post_slot_id=post_slot_id,
                        author_handle=author.get("handle", ""),
                        content=content,
                        bluesky_cid=post.get("cid"),
                        fetched_at=now,
                        in_reply_to_id=post_uri,
                    ))
                walk(reply_wrapper)

        walk(thread)
        return comments
