"""Platform registry — single source of truth for platform limits and config.

Adding a new platform only requires:
1. Adding an enum value to Platform
2. Adding entries to PLATFORM_LIMITS and PLATFORM_URL_SUFFIXES
Zero changes to core logic or dispatcher code.
"""
from __future__ import annotations
from enum import Enum


class Platform(str, Enum):
    MASTODON = "mastodon"
    BLUESKY = "bluesky"


PLATFORM_LIMITS: dict[Platform, int] = {
    Platform.MASTODON: 500,
    Platform.BLUESKY: 300,
}

# Approximate length of "\n\nhttps://..." appended to posts
PLATFORM_URL_SUFFIXES: dict[Platform, int] = {
    Platform.MASTODON: 20,
    Platform.BLUESKY: 20,
}


def get_limit(platform: str) -> int:
    """Get character limit for a platform by name string.

    Accepts either the enum value or a plain string like "mastodon" | "bluesky".
    Raises ValueError for unknown platforms — do not silently fall back to 280.
    """
    # Try direct lookup first
    if isinstance(platform, Platform):
        limit = PLATFORM_LIMITS.get(platform)
        if limit is None:
            raise ValueError(f"Unknown platform enum value: {platform!r}")
        return limit
    # Look up by string name
    for p, limit in PLATFORM_LIMITS.items():
        if p.value == platform:
            return limit
    raise ValueError(
        f"Unknown platform '{platform}'. "
        f"Supported platforms: {', '.join(p.value for p in Platform)}"
    )
