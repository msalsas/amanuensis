from __future__ import annotations
from datetime import datetime, timezone
import asyncio
import httpx
from config.schemas import RawStory

HN_BASE = "https://hacker-news.firebaseio.com/v0"


class HNAdapter:
    async def fetch(self, limit: int = 10) -> list[RawStory]:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{HN_BASE}/topstories.json")
            resp.raise_for_status()
            ids = resp.json()[:limit]

            tasks = [client.get(f"{HN_BASE}/item/{item_id}.json") for item_id in ids]
            responses = await asyncio.gather(*tasks, return_exceptions=True)

        stories = []
        for resp in responses:
            if isinstance(resp, Exception):
                continue
            item = resp.json()
            url = item.get("url")
            if not url:
                continue
            stories.append(
                RawStory(
                    id=f"hn_{item['id']}",
                    title=item.get("title", ""),
                    url=url,
                    source="hn",
                    category="TECH",
                    fetched_at=datetime.fromtimestamp(item.get("time", 0), tz=timezone.utc),
                    points=item.get("score", 0),
                )
            )
        return stories
