from __future__ import annotations
from datetime import datetime, timezone
import html
import re
import httpx
from config.schemas import RawStory


def _strip_html(text: str, max_chars: int = 600) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]

_ALGOLIA_URL = "https://hn.algolia.com/api/v1/search_by_date"


class AskHNAdapter:
    """Fetches recent 'Ask HN' discussion posts and tags them as PERSONAL."""

    async def fetch(self, limit: int = 10) -> list[RawStory]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                _ALGOLIA_URL,
                params={"tags": "ask_hn", "hitsPerPage": limit},
            )
            resp.raise_for_status()
            hits = resp.json().get("hits", [])

        stories = []
        for hit in hits:
            title = (hit.get("title") or "").strip()
            if not title:
                continue
            # Ask HN posts have no external URL — link to the HN thread itself
            url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit['objectID']}"
            try:
                fetched_at = datetime.fromisoformat(hit["created_at"].replace("Z", "+00:00"))
            except Exception:
                fetched_at = datetime.now(tz=timezone.utc)
            raw_summary = (hit.get("story_text") or "").strip()
            stories.append(
                RawStory(
                    id=f"askhn_{hit['objectID']}",
                    title=title,
                    url=url,
                    source="ask_hn",
                    category="PERSONAL",
                    fetched_at=fetched_at,
                    summary=_strip_html(raw_summary) if raw_summary else None,
                )
            )
        return stories
