"""Tests for social/bluesky_comment_fetcher.py"""
import pytest
import httpx
import respx

BSKY_BASE = "https://bsky.social/xrpc"
POST_URI = "at://did:plc:abc123/app.bsky.feed.post/rkey001"
HANDLE = "alexa.bsky.social"
SESSION_RESPONSE = {"accessJwt": "jwt-token", "did": "did:plc:abc123"}


def make_fetcher():
    from social.bluesky_comment_fetcher import BlueskyCommentFetcher
    return BlueskyCommentFetcher(handle=HANDLE, app_password="test-pass")


def make_reply_post(uri: str, cid: str, handle: str, text: str) -> dict:
    return {
        "post": {
            "uri": uri,
            "cid": cid,
            "author": {"handle": handle},
            "record": {"text": text},
        }
    }


def make_thread_response(replies: list) -> dict:
    return {
        "thread": {
            "post": {"uri": POST_URI, "cid": "root-cid"},
            "replies": replies,
        }
    }


@pytest.mark.asyncio
async def test_fetch_replies_returns_direct_replies():
    fetcher = make_fetcher()
    replies = [
        make_reply_post("at://did/post/r1", "cid1", "alice.bsky.social", "Love this"),
        make_reply_post("at://did/post/r2", "cid2", "bob.bsky.social", "Agree with Rust"),
    ]

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.get(f"{BSKY_BASE}/app.bsky.feed.getPostThread").mock(
            return_value=httpx.Response(200, json=make_thread_response(replies))
        )
        comments = await fetcher.fetch_replies(POST_URI, "slot_001")

    assert len(comments) == 2
    handles = {c.author_handle for c in comments}
    assert "alice.bsky.social" in handles
    assert "bob.bsky.social" in handles


@pytest.mark.asyncio
async def test_fetch_replies_sets_correct_fields():
    fetcher = make_fetcher()
    replies = [
        make_reply_post("at://did/post/r1", "cid-abc", "carol.bsky.social", "Great take"),
    ]

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.get(f"{BSKY_BASE}/app.bsky.feed.getPostThread").mock(
            return_value=httpx.Response(200, json=make_thread_response(replies))
        )
        comments = await fetcher.fetch_replies(POST_URI, "slot_001")

    c = comments[0]
    assert c.platform == "bluesky"
    assert c.comment_id == "bluesky:at://did/post/r1"
    assert c.bluesky_cid == "cid-abc"
    assert c.in_reply_to_id == POST_URI
    assert c.post_slot_id == "slot_001"


@pytest.mark.asyncio
async def test_fetch_replies_skips_empty_text():
    fetcher = make_fetcher()
    replies = [
        make_reply_post("at://did/post/r1", "cid1", "spammer.bsky.social", ""),
        make_reply_post("at://did/post/r2", "cid2", "alice.bsky.social", "Real comment"),
    ]

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.get(f"{BSKY_BASE}/app.bsky.feed.getPostThread").mock(
            return_value=httpx.Response(200, json=make_thread_response(replies))
        )
        comments = await fetcher.fetch_replies(POST_URI, "slot_001")

    assert len(comments) == 1
    assert comments[0].author_handle == "alice.bsky.social"


def make_nested_reply(uri: str, cid: str, handle: str, text: str, children: list) -> dict:
    return {
        "post": {
            "uri": uri,
            "cid": cid,
            "author": {"handle": handle},
            "record": {"text": text},
        },
        "replies": children,
    }


@pytest.mark.asyncio
async def test_fetch_replies_walks_nested_threads_and_skips_self():
    """Replies-to-replies must be ingested too, and Alexa's own posts skipped."""
    fetcher = make_fetcher()
    alexa_reply = make_nested_reply(
        "at://did/post/r1-alexa", "cid-r1", HANDLE, "Alexa's reply",
        [make_nested_reply(
            "at://did/post/r2-dave", "cid-r2", "dave.bsky.social",
            "reply to Alexa's reply", [],
        )],
    )
    direct_reply = make_nested_reply(
        "at://did/post/r3", "cid-r3", "erin.bsky.social", "direct reply", [],
    )

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.get(f"{BSKY_BASE}/app.bsky.feed.getPostThread").mock(
            return_value=httpx.Response(200, json=make_thread_response([alexa_reply, direct_reply]))
        )
        comments = await fetcher.fetch_replies(POST_URI, "slot_001")

    handles = {c.author_handle for c in comments}
    assert handles == {"dave.bsky.social", "erin.bsky.social"}, (
        "should include nested reply-to-reply and direct reply, but skip Alexa's own"
    )
    assert all(c.in_reply_to_id == POST_URI for c in comments)


@pytest.mark.asyncio
async def test_fetch_replies_returns_empty_on_no_replies():
    fetcher = make_fetcher()

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.get(f"{BSKY_BASE}/app.bsky.feed.getPostThread").mock(
            return_value=httpx.Response(200, json=make_thread_response([]))
        )
        comments = await fetcher.fetch_replies(POST_URI, "slot_001")

    assert comments == []
