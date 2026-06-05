from __future__ import annotations
from datetime import datetime
import httpx
from config.schemas import RawStory


class LobstersAdapter:
    async def fetch(self, limit: int = 10) -> list[RawStory]:
        async with httpx.AsyncClient() as client:
            resp = await client.get("https://lobste.rs/hottest.json")
            resp.raise_for_status()
            items = resp.json()[:limit]

        stories = []
        for item in items:
            url = item.get("url", "")
            if not url:
                continue
            stories.append(
                RawStory(
                    id=f"lobsters_{item['short_id']}",
                    title=item.get("title", ""),
                    url=url,
                    source="lobsters",
                    category="TECH",
                    fetched_at=datetime.fromisoformat(item["created_at"].replace("Z", "+00:00")),
                    points=item.get("score", 0),
                )
            )
        return stories
