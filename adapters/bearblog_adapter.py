from __future__ import annotations
from datetime import datetime, timezone
from lxml import etree
import httpx
from config.schemas import RawStory

BEARBLOG_FEED_URL = "https://bearblog.dev/discover/feed/"
_ATOM_NS = "http://www.w3.org/2005/Atom"
_HEADERS = {"User-Agent": "amanuensis/0.1 (local bot)"}


class BearBlogAdapter:
    async def fetch(self, limit: int = 10) -> list[RawStory]:
        async with httpx.AsyncClient(headers=_HEADERS) as client:
            resp = await client.get(BEARBLOG_FEED_URL)
            resp.raise_for_status()
            content = resp.text

        parser = etree.XMLParser(recover=True)
        root = etree.fromstring(content.encode(), parser)

        stories = []
        for entry in root.findall(f"{{{_ATOM_NS}}}entry")[:limit]:
            title = (entry.findtext(f"{{{_ATOM_NS}}}title") or "").strip()
            link_el = entry.find(f"{{{_ATOM_NS}}}link[@rel='alternate']")
            if link_el is None:
                link_el = entry.find(f"{{{_ATOM_NS}}}link")
            url = (link_el.get("href") if link_el is not None else "").strip()
            if not url:
                continue
            updated_str = entry.findtext(f"{{{_ATOM_NS}}}updated") or ""
            try:
                fetched_at = datetime.fromisoformat(updated_str)
            except Exception:
                fetched_at = datetime.now(tz=timezone.utc)

            stories.append(
                RawStory(
                    id=f"bearblog_{abs(hash(url))}",
                    title=title,
                    url=url,
                    source="bearblog",
                    category="TECH",
                    fetched_at=fetched_at,
                )
            )
        return stories
