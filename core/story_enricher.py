"""Fetch the article behind a story URL and produce a neutral factual summary.

This sits between curator filtering and post generation. Without it, the model
only sees `story.title` and has to guess at the article's content — that's how
the Craig-Venter-obituary-routed-to-tech-critique failure happened. With it,
the model gets a 1-2 sentence neutral factual summary so the prompt can
ground its critique in something real.

Pipeline per story:
  1. fetch URL → HTML
  2. extract main text (lxml-based heuristic: longest body of <p> tags)
  3. LLM-summarize → 200-400 char neutral, factual, NO critique or spin
  4. populate `story.summary`

On any failure (timeout, paywall, empty extract, LM error) the enricher
returns None and the caller drops the slot.

The summary is cached on disk keyed on URL hash with a 24h TTL so reruns,
regens, and the dispatcher don't refetch.
"""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
from typing import Awaitable, Callable

import httpx
from loguru import logger
from lxml import html as lxml_html

from config.schemas import RawStory


CallLM = Callable[[str, str], Awaitable[str]]

_FETCH_TIMEOUT = 15.0
_USER_AGENT = "Mozilla/5.0 (compatible; AlexaPavlovaBot/1.0; +https://example.com)"
_MIN_BODY_CHARS = 200
_MAX_BODY_CHARS = 2000
_CACHE_TTL_S = 24 * 60 * 60

_SUMMARY_SYSTEM = (
    "You produce neutral, factual summaries of articles. No opinion, no spin, "
    "no editorialising. State only what the article says, not whether it's "
    "right or wrong. Output 1-3 sentences, total 250-400 characters. No "
    "preamble, no quotes around the output."
)


def _summary_user(title: str, url: str, body: str) -> str:
    return (
        f"Article title: {title}\n"
        f"URL: {url}\n\n"
        f"Article body (extracted):\n{body}\n\n"
        "Write a neutral 1-3 sentence factual summary of what the article "
        "says. State the topic, the main claim or finding, and one notable "
        "detail. Do NOT include opinion, critique, or framing. If the article "
        "is an obituary, news event, or non-technical piece, say so plainly "
        "in the first sentence."
    )


def _extract_main_text(html: str) -> str:
    """Heuristic main-text extraction without a heavy dependency.

    Strategy: drop <script>, <style>, <nav>, <footer>, <aside>; collect
    text from <p> and <article> elements; concatenate, collapse whitespace.
    Good enough for blog posts, HN-linked articles, news pages. Fails on
    JS-heavy SPAs (returns empty/short string → caller treats as failure).
    """
    try:
        tree = lxml_html.fromstring(html)
    except Exception:
        return ""

    for tag in ("script", "style", "nav", "footer", "aside", "header", "form", "noscript"):
        for el in tree.iter(tag):
            el.drop_tree()

    parts: list[str] = []
    for el in tree.iter("p"):
        text = (el.text_content() or "").strip()
        if len(text) >= 30:
            parts.append(text)

    if not parts:
        for el in tree.iter("article"):
            text = (el.text_content() or "").strip()
            if len(text) >= 30:
                parts.append(text)

    body = " ".join(parts)
    body = " ".join(body.split())
    return body[:_MAX_BODY_CHARS]


class StoryEnricher:
    def __init__(
        self,
        call_lm: CallLM,
        cache_dir: Path | str = "profiles/.url_cache",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._call_lm = call_lm
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = client

    def _cache_path(self, url: str) -> Path:
        h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
        return self._cache_dir / f"{h}.json"

    def _read_cache(self, url: str) -> dict | None:
        """Return cached {summary, body} dict, or None if missing/expired/corrupt.

        Older cache entries may lack `body` — caller should handle that.
        """
        path = self._cache_path(url)
        if not path.exists():
            return None
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if time.time() - blob.get("ts", 0) > _CACHE_TTL_S:
            return None
        if not blob.get("summary"):
            return None
        return {"summary": blob["summary"], "body": blob.get("body")}

    def _write_cache(self, url: str, summary: str, body: str) -> None:
        try:
            self._cache_path(url).write_text(
                json.dumps({"ts": time.time(), "summary": summary, "body": body}),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning(f"[enricher] cache write failed for {url}: {e!r}")

    async def _fetch(self, url: str) -> str:
        if self._client is not None:
            r = await self._client.get(url, follow_redirects=True, timeout=_FETCH_TIMEOUT)
            r.raise_for_status()
            return r.text
        async with httpx.AsyncClient(
            headers={"User-Agent": _USER_AGENT}, follow_redirects=True, timeout=_FETCH_TIMEOUT,
        ) as client:
            r = await client.get(url)
            r.raise_for_status()
            return r.text

    async def enrich(self, story: RawStory) -> RawStory | None:
        """Return a copy of `story` with `summary` populated, or None on failure.

        Skip enrichment for internal/raw stories — they have no real URL.
        If `story.summary` is already populated (e.g. ask_hn), keep it as-is.
        """
        if story.source == "internal" or not story.url or story.url == "https://example.com":
            return story
        if story.summary:
            return story

        cached = self._read_cache(story.url)
        if cached:
            return story.model_copy(update={"summary": cached["summary"], "body": cached.get("body")})

        try:
            html = await self._fetch(story.url)
        except Exception as e:
            logger.warning(f"[enricher] fetch failed for {story.url}: {e!r} — skipping slot")
            return None

        body = _extract_main_text(html)
        if len(body) < _MIN_BODY_CHARS:
            logger.warning(
                f"[enricher] extracted body too short ({len(body)} chars) for {story.url} — skipping slot"
            )
            return None

        try:
            summary = (await self._call_lm(_SUMMARY_SYSTEM, _summary_user(story.title, story.url, body))).strip()
        except Exception as e:
            logger.warning(f"[enricher] summarize LM failed for {story.url}: {e!r} — skipping slot")
            return None

        if len(summary) < 40:
            logger.warning(f"[enricher] summary too short for {story.url}: {summary!r} — skipping slot")
            return None

        self._write_cache(story.url, summary, body)
        return story.model_copy(update={"summary": summary, "body": body})
