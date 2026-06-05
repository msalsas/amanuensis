"""Tests for adapters/bearblog_adapter.py"""
import pytest
import httpx

_ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <id>bearblog</id>
  <title>Bear Blog Trending Posts</title>
  <updated>2026-04-12T10:00:00+00:00</updated>
  <entry>
    <id>https://example.bearblog.dev/plain-text/</id>
    <title>Why I love plain text</title>
    <updated>2026-04-12T10:00:00+00:00</updated>
    <link href="https://example.bearblog.dev/plain-text/" rel="alternate"/>
  </entry>
</feed>"""

_FEED_URL = "https://bearblog.dev/discover/feed/"


@pytest.mark.asyncio
async def test_bearblog_adapter_empty_feed_returns_empty():
    """Feed with no entries must return [] without raising."""
    from adapters.bearblog_adapter import BearBlogAdapter
    import respx

    empty_feed = '<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'

    async with respx.mock() as mock:
        mock.get(_FEED_URL).mock(return_value=httpx.Response(200, text=empty_feed))
        stories = await BearBlogAdapter().fetch(limit=5)

    assert stories == []


@pytest.mark.asyncio
async def test_bearblog_adapter_skips_entries_without_url():
    """Entries missing a <link href> are silently skipped."""
    from adapters.bearblog_adapter import BearBlogAdapter
    import respx

    feed_missing_link = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>No link here</title>
    <updated>2026-04-12T10:00:00+00:00</updated>
  </entry>
  <entry>
    <title>Has link</title>
    <updated>2026-04-12T10:00:00+00:00</updated>
    <link href="https://example.bearblog.dev/ok/" rel="alternate"/>
  </entry>
</feed>"""

    async with respx.mock() as mock:
        mock.get(_FEED_URL).mock(return_value=httpx.Response(200, text=feed_missing_link))
        stories = await BearBlogAdapter().fetch(limit=5)

    assert len(stories) == 1
    assert stories[0].url == "https://example.bearblog.dev/ok/"


@pytest.mark.asyncio
async def test_bearblog_adapter_returns_stories():
    from adapters.bearblog_adapter import BearBlogAdapter
    import respx

    async with respx.mock() as mock:
        mock.get(_FEED_URL).mock(return_value=httpx.Response(200, text=_ATOM_FEED))
        stories = await BearBlogAdapter().fetch(limit=5)

    assert len(stories) == 1
    assert stories[0].source == "bearblog"
    assert stories[0].title == "Why I love plain text"
    assert stories[0].url == "https://example.bearblog.dev/plain-text/"
