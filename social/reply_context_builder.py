"""Builds a ReplyContext from a Comment for a given publisher.

Centralizes the platform-specific knowledge of how Comment IDs and post URIs
encode into the fields a publisher needs for threading. The Telegram listener
calls this helper instead of branching on `reply.platform`.
"""
from __future__ import annotations
from typing import TYPE_CHECKING, cast, Protocol

from config.schemas import Comment, ReplyContext
from social.base_publisher import Publisher

if TYPE_CHECKING:
    from social.bluesky_publisher import BlueskyPublisher


class _SupportsPublishedLookup(Protocol):
    async def get_published_posts(self, since=None) -> list[dict]: ...


class _BlueskyCidFetcher(Protocol):
    """Protocol for publishers that can fetch record CIDs (e.g. Bluesky)."""

    async def fetch_record_cid(self, uri: str) -> str: ...


async def build_reply_context(
    publisher: Publisher,
    comment: Comment,
    post_slot_id: str,
    memory_service: _SupportsPublishedLookup,
) -> ReplyContext:
    """Construct a ReplyContext suitable for `publisher.publish_reply()`.

    Mastodon: parent_uri is the comment's status_id; root fields ignored.
    Bluesky:  root_uri/cid come from the original post (memory_service);
              parent_uri is the comment URI; parent_cid comes from the comment.
              If root_cid is missing in storage, fetch it from Bluesky.
    """
    if publisher.platform == "mastodon":
        cid = comment.comment_id
        # Validate that the comment ID has the expected prefix; strip it safely.
        if not cid.startswith("mastodon:"):
            raise ValueError(
                f"Mastodon comment ID missing 'mastodon:' prefix: {cid!r}. "
                "This may indicate a storage corruption or migration issue."
            )
        parent_id = cid.removeprefix("mastodon:")
        return ReplyContext(parent_uri=parent_id)

    if publisher.platform == "bluesky":
        posts = await memory_service.get_published_posts()
        post_row = next((p for p in posts if p["slot_id"] == post_slot_id), None)
        root_uri = post_row["bluesky_post_uri"] if post_row else comment.in_reply_to_id
        root_cid = post_row.get("bluesky_post_cid") if post_row else None
        if not root_cid:
            root_cid = await cast(_BlueskyCidFetcher, publisher).fetch_record_cid(root_uri)
        parent_uri = comment.comment_id.removeprefix("bluesky:")
        parent_cid = comment.bluesky_cid
        if not parent_cid:
            raise ValueError(f"Bluesky comment {comment.comment_id} has no bluesky_cid")
        return ReplyContext(
            root_uri=root_uri,
            root_cid=root_cid,
            parent_uri=parent_uri,
            parent_cid=parent_cid,
        )

    raise ValueError(f"Unknown publisher platform: {publisher.platform!r}")
