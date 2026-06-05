"""Tests for adapters/lobsters_adapter.py — written before implementation (TDD)."""
import pytest
import httpx

MOCK_LOBSTERS = [
    {
        "short_id": "abc",
        "title": "Writing faster parsers in Rust",
        "url": "https://example.com/parsers",
        "tags": ["rust", "performance"],
        "created_at": "2026-04-12T10:00:00.000Z",
    }
]


@pytest.mark.asyncio
async def test_lobsters_adapter_returns_tech_stories():
    from adapters.lobsters_adapter import LobstersAdapter
    import respx

    async with respx.mock() as mock:
        mock.get("https://lobste.rs/hottest.json").mock(
            return_value=httpx.Response(200, json=MOCK_LOBSTERS)
        )
        adapter = LobstersAdapter()
        stories = await adapter.fetch(limit=10)

    assert len(stories) == 1
    assert stories[0].category == "TECH"
    assert stories[0].source == "lobsters"
    assert stories[0].title == "Writing faster parsers in Rust"
