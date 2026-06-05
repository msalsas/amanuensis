from __future__ import annotations
from datetime import datetime, timezone
from config.schemas import RawStory, ProfileConfig


# Hosts that the lxml-based enricher cannot extract main text from, either
# because they are JS-rendered SPAs, behind paywalls, or block scrapers.
# Update by observation; over-blocking just wastes a few candidates.
_UNFETCHABLE_HOSTS = (
    "mastodon.social",
    "mastodon.online",
    "hachyderm.io",
    "fosstodon.org",
    "infosec.exchange",
    "grapheneos.social",
    "bsky.app",
    "twitter.com",
    "x.com/",  # bare `x.com` is too broad
    "nytimes.com",
    "wsj.com",
    "ft.com",
    "bloomberg.com",
    "washingtonpost.com",
)


class Curator:
    def __init__(self):
        self._seen: set[str] = set()

    def seed(self, titles: list[str]) -> None:
        """Pre-populate seen set with previously published story titles."""
        for title in titles:
            self._seen.add(title.lower().strip())

    def filter(self, stories: list[RawStory]) -> list[RawStory]:
        """Remove duplicates by URL and title."""
        result = []
        for story in stories:
            key_url = story.url.lower().strip()
            key_title = story.title.lower().strip()
            if key_url in self._seen or key_title in self._seen:
                continue
            self._seen.add(key_url)
            self._seen.add(key_title)
            result.append(story)
        return result

    def is_relevant(self, story: RawStory, profile: ProfileConfig) -> bool:
        """Return False if any banned topic appears in title or URL."""
        text = f"{story.title} {story.url}".lower()
        for topic in profile.banned_topics:
            if topic.lower() in text:
                return False
        return True

    def is_engageable(self, story: RawStory) -> bool:
        """Return False for stories the persona can't engage with productively.

        Recurring failure modes this filter prevents:

        1. HN Ask threads / question-shaped titles: the OP is asking for help
           or genuinely curious. The model consistently reads these as claims
           to rebut and punches down at the asker.
        2. Low-engagement HN items: threads with score < 50 are typically thin
           — one question, maybe one snarky reply. There's nothing to react
           to, and the model fills the void with stock cynicism.
        3. Hosts the enricher cannot extract from: Mastodon (JS-rendered SPA,
           empty body), Bluesky web app (same), Twitter/X (auth wall),
           paywalled news (403). Skipping these up-front saves a fetch per
           story and keeps top-ranked candidates eligible.

        Articles with real bodies (blogs, news, project pages) always pass —
        they have substance for the model to read and grounding to react to.
        """
        title = story.title.strip()
        title_lower = title.lower()

        # Question-shaped titles or Ask HN prefixes
        if title.endswith("?") or title_lower.startswith("ask hn:") or title_lower.startswith("ask hn "):
            return False

        # HN-specific thinness check: low-engagement comment threads typically
        # don't have an extractable body for the model to ground against.
        is_hn = story.source in ("hn", "hackernews") or "news.ycombinator.com" in story.url
        if is_hn and story.points < 50:
            return False

        # Hosts the enricher reliably fails on — drop before the fetch tries.
        url_lower = story.url.lower()
        for blocked in _UNFETCHABLE_HOSTS:
            if blocked in url_lower:
                return False

        return True

    def score(self, story: RawStory, profile: ProfileConfig) -> float:
        """Rank a story by fit-with-persona and source popularity.

        Higher = better. Used by BatchFactory to sort the candidate pool
        before slicing top-N into slots, so the strongest stories beat
        first-fetched-wins ordering.
        """
        title = story.title.lower()
        s = 0.0

        # Source popularity. HN front page ~300pts → +6; cap so a single
        # viral story can't drown out persona fit.
        s += min(story.points / 50.0, 10.0)

        # Domain fit — broad keyword match. She has *something* to say.
        s += 2.0 * sum(1 for kw in profile.interests if kw.lower() in title)

        # Angle fit — she has a *known sharp take* on this topic.
        s += 3.0 * sum(1 for kw in profile.angles if kw.lower() in title)

        # Freshness. Free for the first 12h, then linear decay.
        # Tolerate naive datetimes by assuming UTC.
        fetched_at = story.fetched_at
        if fetched_at.tzinfo is None:
            fetched_at = fetched_at.replace(tzinfo=timezone.utc)
        age_h = (datetime.now(tz=timezone.utc) - fetched_at).total_seconds() / 3600.0
        s -= max(0.0, age_h - 12.0) * 0.1

        return s
