"""Tests for adapters/hn_adapter.py — written before implementation (TDD)."""
import pytest
from unittest.mock import AsyncMock, patch
import httpx


MOCK_TOP_STORIES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
MOCK_ITEM = {
    "id": 1,
    "title": "Rust is fast",
    "url": "https://example.com/rust",
    "by": "hacker",
    "time": 1712923200,
    "type": "story",
}


@pytest.mark.asyncio
async def test_hn_adapter_returns_raw_stories(respx_mock=None):
    from adapters.hn_adapter import HNAdapter
    import respx

    async with respx.mock(assert_all_called=False) as mock:
        mock.get("https://hacker-news.firebaseio.com/v0/topstories.json").mock(
            return_value=httpx.Response(200, json=MOCK_TOP_STORIES)
        )
        for i in range(1, 11):
            mock.get(f"https://hacker-news.firebaseio.com/v0/item/{i}.json").mock(
                return_value=httpx.Response(200, json={**MOCK_ITEM, "id": i, "title": f"Story {i}"})
            )
        adapter = HNAdapter()
        stories = await adapter.fetch(limit=10)

    assert len(stories) == 10
    for s in stories:
        assert s.category == "TECH"
        assert s.source == "hn"
        assert s.url.startswith("http")
        assert s.title


@pytest.mark.asyncio
async def test_hn_adapter_skips_items_without_url():
    from adapters.hn_adapter import HNAdapter
    import respx

    item_no_url = {**MOCK_ITEM, "url": None}

    async with respx.mock(assert_all_called=False) as mock:
        mock.get("https://hacker-news.firebaseio.com/v0/topstories.json").mock(
            return_value=httpx.Response(200, json=[1, 2])
        )
        mock.get("https://hacker-news.firebaseio.com/v0/item/1.json").mock(
            return_value=httpx.Response(200, json=item_no_url)
        )
        mock.get("https://hacker-news.firebaseio.com/v0/item/2.json").mock(
            return_value=httpx.Response(200, json={**MOCK_ITEM, "id": 2})
        )
        adapter = HNAdapter()
        stories = await adapter.fetch(limit=2)

    assert len(stories) == 1
    assert stories[0].id == "hn_2"
