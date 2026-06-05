from __future__ import annotations
import re
import uuid
from datetime import date, datetime, timedelta, timezone

from config.platform import get_limit
from config.protocols import SupportsBrain
from config.schemas import RawStory, Post, ProfileConfig


# Compiled regex patterns for text processing
HASHTAG_RE = re.compile(r'\s*#\w+')
PUNCT_RE = re.compile(r"[^\w\s]")


def norm(s: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    return " ".join(PUNCT_RE.sub(" ", s.lower()).split())


def strip_title_prefix(text: str, story_title: str) -> str:
    """Remove a leading story-title echo from the post text if present.

    Skips the strip if the remainder starts with a lowercase letter — that
    indicates a dangling predicate (e.g. "claims to..." after stripping the
    subject), which produces an ungrammatical fragment.
    """
    nt = norm(text)
    ns = norm(story_title)
    if nt.startswith(ns):
        stripped = text[len(story_title):].lstrip(" —:-?!.,\n")
        if len(stripped.strip()) >= 30 and not stripped[0].islower():
            return stripped.strip()
    return text


def body_budget(story: "RawStory", platform: str) -> int:
    """Exact char budget for the post body, accounting for the URL that will be appended."""
    limit = get_limit(platform)
    if story.source == "internal" or not story.url or story.url == "https://example.com":
        return limit
    suffix = f"\n\n{story.url}"
    budget = limit - len(suffix)
    return max(budget, 50)  # never starve the body below 50 chars


async def finalize_post_text(text: str, story: "RawStory", platform: str, brain: SupportsBrain) -> str:
    """Append source URL. Loops LLM condense calls until body + URL fits within the limit."""
    if story.source == "internal" or not story.url or story.url == "https://example.com":
        return text
    suffix = f"\n\n{story.url}"
    limit = get_limit(platform)
    if len(text) + len(suffix) <= limit:
        return text + suffix
    body_budget_val = limit - len(suffix)
    if body_budget_val <= 0:
        return text
    body = text
    for attempt in range(5):
        budget = max(body_budget_val - attempt * 10, 50)
        body = await brain.condense_to(body, budget)
        if len(body) + len(suffix) <= limit:
            break
    return body + suffix


def is_usable(text: str, story_title: str) -> bool:
    """Return False if the model output is empty or is just the story title."""
    t = text.strip()
    if len(t) < 30:
        return False
    if norm(t) == norm(story_title):
        return False
    return True
