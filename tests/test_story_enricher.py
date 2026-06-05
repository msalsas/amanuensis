"""Tests for core/story_enricher.py — fetches article body and LLM-summarizes
it before passing the story into post generation."""
from __future__ import annotations
from datetime import datetime, timezone

import httpx
import pytest
import respx

from config.schemas import RawStory
from core.story_enricher import StoryEnricher, _extract_main_text


def _story(url: str = "https://example.com/post", summary: str | None = None) -> RawStory:
    return RawStory(
        id="abc",
        title="A test article",
        url=url,
        source="hn",
        category="TECH",
        fetched_at=datetime.now(tz=timezone.utc),
        summary=summary,
    )


_HTML_GOOD = """
<html><body>
  <header><nav>menu</nav></header>
  <article>
    <p>This is the first paragraph of the article. It explains the main idea.</p>
    <p>This second paragraph adds important detail about the topic at hand.</p>
    <p>And this third paragraph wraps things up with a notable conclusion.</p>
  </article>
  <footer>copyright</footer>
</body></html>
"""

_HTML_EMPTY_SPA = "<html><body><div id='root'></div><script>app()</script></body></html>"


def _stub_lm(reply: str):
    async def _call(system: str, user: str) -> str:
        return reply
    return _call


# ── _extract_main_text ───────────────────────────────────────────────────────

def test_extract_main_text_pulls_paragraphs():
    text = _extract_main_text(_HTML_GOOD)
    assert "first paragraph" in text
    assert "second paragraph" in text
    assert "third paragraph" in text
    assert "menu" not in text
    assert "copyright" not in text


def test_extract_main_text_returns_empty_for_spa():
    assert _extract_main_text(_HTML_EMPTY_SPA) == ""


# ── StoryEnricher.enrich happy path ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_enrich_populates_summary(tmp_path):
    enricher = StoryEnricher(
        call_lm=_stub_lm("This article describes a topic. It claims X. It does not address Y."),
        cache_dir=tmp_path,
    )
    async with respx.mock(assert_all_called=False) as mock:
        mock.get("https://example.com/post").mock(return_value=httpx.Response(200, text=_HTML_GOOD))
        result = await enricher.enrich(_story())
    assert result is not None
    assert result.summary is not None
    assert "claims X" in result.summary


# ── failure modes — return None so caller drops the slot ────────────────────

@pytest.mark.asyncio
async def test_enrich_returns_none_on_fetch_error(tmp_path):
    enricher = StoryEnricher(call_lm=_stub_lm("ignored"), cache_dir=tmp_path)
    async with respx.mock(assert_all_called=False) as mock:
        mock.get("https://example.com/post").mock(side_effect=httpx.ConnectError("boom"))
        result = await enricher.enrich(_story())
    assert result is None


@pytest.mark.asyncio
async def test_enrich_returns_none_on_404(tmp_path):
    enricher = StoryEnricher(call_lm=_stub_lm("ignored"), cache_dir=tmp_path)
    async with respx.mock(assert_all_called=False) as mock:
        mock.get("https://example.com/post").mock(return_value=httpx.Response(404, text=""))
        result = await enricher.enrich(_story())
    assert result is None


@pytest.mark.asyncio
async def test_enrich_returns_none_on_short_extract(tmp_path):
    """JS-heavy SPAs produce empty extracts — slot must drop."""
    enricher = StoryEnricher(call_lm=_stub_lm("ignored"), cache_dir=tmp_path)
    async with respx.mock(assert_all_called=False) as mock:
        mock.get("https://example.com/post").mock(return_value=httpx.Response(200, text=_HTML_EMPTY_SPA))
        result = await enricher.enrich(_story())
    assert result is None


@pytest.mark.asyncio
async def test_enrich_returns_none_on_lm_error(tmp_path):
    async def _broken(system, user):
        raise RuntimeError("LM down")
    enricher = StoryEnricher(call_lm=_broken, cache_dir=tmp_path)
    async with respx.mock(assert_all_called=False) as mock:
        mock.get("https://example.com/post").mock(return_value=httpx.Response(200, text=_HTML_GOOD))
        result = await enricher.enrich(_story())
    assert result is None


# ── pass-through cases ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_enrich_passes_through_internal_stories(tmp_path):
    enricher = StoryEnricher(call_lm=_stub_lm("ignored"), cache_dir=tmp_path)
    internal = RawStory(
        id="raw1", title="Raw thought", url="https://example.com",
        source="internal", category="RAW",
        fetched_at=datetime.now(tz=timezone.utc), summary="some seed",
    )
    result = await enricher.enrich(internal)
    assert result is internal


@pytest.mark.asyncio
async def test_enrich_keeps_existing_summary(tmp_path):
    """ask_hn provides its own story_text — don't refetch."""
    enricher = StoryEnricher(call_lm=_stub_lm("would not appear"), cache_dir=tmp_path)
    pre_filled = _story(summary="already populated by adapter")
    result = await enricher.enrich(pre_filled)
    assert result.summary == "already populated by adapter"


# ── caching ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_enrich_uses_cache_on_second_call(tmp_path):
    """Second call for same URL must not refetch or re-summarize."""
    calls = {"lm": 0, "http": 0}

    async def _count_lm(system, user):
        calls["lm"] += 1
        return "Cached summary text long enough to pass length check please."

    enricher = StoryEnricher(call_lm=_count_lm, cache_dir=tmp_path)
    async with respx.mock(assert_all_called=False) as mock:
        route = mock.get("https://example.com/post").mock(return_value=httpx.Response(200, text=_HTML_GOOD))
        await enricher.enrich(_story())
        await enricher.enrich(_story())
        calls["http"] = route.call_count

    assert calls["lm"] == 1
    assert calls["http"] == 1
