"""Tests for config/platform.py — Platform registry."""
import pytest
from config.platform import get_limit, Platform


def test_get_limit_returns_correct_values():
    """get_limit should return 500 for mastodon and 300 for bluesky."""
    assert get_limit("mastodon") == 500
    assert get_limit("bluesky") == 300
    # Also works with enum values
    assert get_limit(Platform.MASTODON) == 500
    assert get_limit(Platform.BLUESKY) == 300


def test_get_limit_unknown_platform_raises():
    """get_limit should raise ValueError for unknown platforms — no silent fallback to 280."""
    with pytest.raises(ValueError, match="Unknown platform"):
        get_limit("instagram")
    with pytest.raises(ValueError, match="Unknown platform"):
        get_limit("twitter")

