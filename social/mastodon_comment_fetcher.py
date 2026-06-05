from __future__ import annotations
import re
from datetime import datetime, timezone
import httpx
from config.schemas import Comment


def _strip_html(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html).strip()


class MastodonCommentFetcher:
    def __init__(self, instance_url: str, access_token: str):
        self.instance_url = instance_url.rstrip("/")
        self.access_token = access_token
        self._self_id: str | None = None

    async def _resolve_self_id(self, client: httpx.AsyncClient, headers: dict) -> str:
        """Cache the authenticated account id so we can skip Alexa's own posts."""
        if self._self_id is not None:
            return self._self_id
        try:
            r = await client.get(
                f"{self.instance_url}/api/v1/accounts/verify_credentials",
                headers=headers,
            )
            r.raise_for_status()
            self._self_id = str(r.json().get("id") or "")
        except Exception:
            self._self_id = ""
        return self._self_id

    async def fetch_replies(self, status_id: str, post_slot_id: str) -> list[Comment]:
        """Fetch every reply in the thread under `status_id`, including
        replies-to-replies. Skips Alexa's own posts so her replies aren't
        re-ingested as fresh comments. `in_reply_to_id` is set to `status_id`
        (the thread root) for every collected reply to match the existing
        contract in reply_context_builder."""
        headers = {"Authorization": f"Bearer {self.access_token}"}
        async with httpx.AsyncClient(timeout=30.0) as client:
            self_id = await self._resolve_self_id(client, headers)
            resp = await client.get(
                f"{self.instance_url}/api/v1/statuses/{status_id}/context",
                headers=headers,
            )
            resp.raise_for_status()
        data = resp.json()

        now = datetime.now(timezone.utc)
        comments: list[Comment] = []
        for item in data.get("descendants", []):
            if self_id and str(item.get("account", {}).get("id")) == self_id:
                continue
            content = _strip_html(item.get("content", ""))
            if not content:
                continue
            comments.append(Comment(
                comment_id=f"mastodon:{item['id']}",
                platform="mastodon",
                post_slot_id=post_slot_id,
                author_handle=item["account"]["acct"],
                content=content,
                bluesky_cid=None,
                fetched_at=now,
                in_reply_to_id=status_id,
            ))
        return comments
