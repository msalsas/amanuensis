"""Contract tests for Publisher.publish_reply across all platform implementations.

Regression coverage for B3/B4: ensures every concrete Publisher correctly threads
ReplyContext fields (root_uri, root_cid, parent_uri, parent_cid) into its API call.

In nested-thread scenarios, root and parent are different posts. If a publisher
collapses them (uses parent_cid where root_cid belongs, or vice-versa), the reply
will appear under the wrong root. These tests use distinct values for root vs
parent so any conflation is caught.
"""
from __future__ import annotations
import json
import pytest
import httpx
import respx
from datetime import datetime, timezone
from unittest.mock import AsyncMock

from config.schemas import PendingReply, ProfileConfig, ReplyContext


# ── Shared fixtures ─────────────────────────────────────────────────────────


def _make_profile() -> ProfileConfig:
    return ProfileConfig(
        name="AlexaPavlova",
        handle="@alexa_pavlova",
        location="Berlin",
        lora={"name": "x", "trigger_word": "x", "weight": 0.3},
        image_dimensions="1024x1024",
        system_prompt_template="system_prompt.j2",
        mood_templates={"tech": "tech_critique.j2"},
        banned_topics=[],
        daily_slots=1,
        slot_distribution={"tech": 1},
        posting_windows=[{"start": "09:00", "end": "10:00"}],
    )


def _make_reply(platform: str) -> PendingReply:
    return PendingReply(
        reply_id="r1",
        comment_id=f"{platform}:c1",
        post_slot_id="slot_001",
        platform=platform,
        reply_text="Nested reply.",
        status="APPROVED",
        created_at=datetime(2026, 4, 24, tzinfo=timezone.utc),
    )


# ── Mastodon contract ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_mastodon_publish_reply_uses_parent_uri_not_root():
    """Mastodon must thread under parent_uri (not root_uri) for nested replies."""
    from social.mastodon_publisher import MastodonPublisher

    instance = "https://mastodon.example"
    publisher = MastodonPublisher.__new__(MastodonPublisher)
    publisher.instance_url = instance
    publisher.access_token = "tok"
    publisher.memory_service = AsyncMock()
    publisher.profile = _make_profile()

    captured: list[dict] = []

    def capture(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "999", "url": f"{instance}/@x/999"})

    ctx = ReplyContext(root_uri="111_root", parent_uri="222_parent")

    async with respx.mock() as mock:
        mock.post(f"{instance}/api/v1/statuses").mock(side_effect=capture)
        await publisher.publish_reply(_make_reply("mastodon"), ctx)

    assert captured[0]["in_reply_to_id"] == "222_parent", (
        "Mastodon must use parent_uri for in_reply_to_id, not root_uri"
    )


# ── Bluesky contract ────────────────────────────────────────────────────────


BSKY_BASE = "https://bsky.social/xrpc"
SESSION_RESPONSE = {"accessJwt": "jwt", "did": "did:plc:abc"}
RECORD_RESPONSE = {"uri": "at://did:plc:abc/app.bsky.feed.post/3xyz", "cid": "bafyresp"}


def _make_bluesky_publisher():
    from social.bluesky_publisher import BlueskyPublisher

    pub = BlueskyPublisher.__new__(BlueskyPublisher)
    pub.handle = "alexa.bsky.social"
    pub.app_password = "pw"
    pub.memory_service = AsyncMock()
    return pub


@pytest.mark.asyncio
async def test_bluesky_publish_reply_distinguishes_root_from_parent():
    """Bluesky must use root_cid and parent_cid as DISTINCT values in nested threads."""
    publisher = _make_bluesky_publisher()
    captured: list[dict] = []

    def capture_record(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=RECORD_RESPONSE)

    ctx = ReplyContext(
        root_uri="at://did/root", root_cid="bafy-ROOT",
        parent_uri="at://did/parent", parent_cid="bafy-PARENT",
    )

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(side_effect=capture_record)
        await publisher.publish_reply(_make_reply("bluesky"), ctx)

    record = captured[0]["record"]
    assert record["reply"]["root"]["uri"] == "at://did/root"
    assert record["reply"]["root"]["cid"] == "bafy-ROOT"
    assert record["reply"]["parent"]["uri"] == "at://did/parent"
    assert record["reply"]["parent"]["cid"] == "bafy-PARENT", (
        "Bluesky must use parent_cid for parent.cid — never collapse it with root_cid"
    )


@pytest.mark.asyncio
async def test_bluesky_publish_reply_rejects_missing_cids():
    """Bluesky requires both CIDs — it must raise rather than send a malformed record."""
    publisher = _make_bluesky_publisher()
    ctx = ReplyContext(root_uri="at://did/root", parent_uri="at://did/parent")

    with pytest.raises(ValueError, match="root_cid and parent_cid"):
        await publisher.publish_reply(_make_reply("bluesky"), ctx)


# ── Cross-platform contract ─────────────────────────────────────────────────


def test_all_publishers_declare_platform_attribute():
    """Every concrete Publisher must set `platform` so the listener can dispatch by name."""
    from social.mastodon_publisher import MastodonPublisher
    from social.bluesky_publisher import BlueskyPublisher

    assert MastodonPublisher.platform == "mastodon"
    assert BlueskyPublisher.platform == "bluesky"
