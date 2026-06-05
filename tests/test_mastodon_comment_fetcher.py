"""Tests for social/mastodon_comment_fetcher.py"""
import pytest
import httpx
import respx

INSTANCE_URL = "https://fosstodon.org"
STATUS_ID = "998877665544"
CONTEXT_URL = f"{INSTANCE_URL}/api/v1/statuses/{STATUS_ID}/context"
VERIFY_URL = f"{INSTANCE_URL}/api/v1/accounts/verify_credentials"
SELF_ID = "1"


def make_fetcher():
    from social.mastodon_comment_fetcher import MastodonCommentFetcher
    return MastodonCommentFetcher(instance_url=INSTANCE_URL, access_token="test-token")


def make_context_response(descendants: list) -> dict:
    return {"ancestors": [], "descendants": descendants}


def make_status(status_id: str, in_reply_to_id: str, content: str, acct: str = "bob", account_id: str = "42") -> dict:
    return {
        "id": status_id,
        "in_reply_to_id": in_reply_to_id,
        "content": f"<p>{content}</p>",
        "account": {"acct": acct, "id": account_id},
    }


def mock_verify(mock, self_id: str = SELF_ID) -> None:
    mock.get(VERIFY_URL).mock(
        return_value=httpx.Response(200, json={"id": self_id, "acct": "alexa_pavlova"})
    )


@pytest.mark.asyncio
async def test_fetch_replies_returns_direct_replies():
    fetcher = make_fetcher()
    descendants = [
        make_status("aaa", STATUS_ID, "Great post!", "alice", account_id="100"),
        make_status("bbb", STATUS_ID, "Rust is awesome", "bob", account_id="200"),
    ]

    async with respx.mock() as mock:
        mock_verify(mock)
        mock.get(CONTEXT_URL).mock(
            return_value=httpx.Response(200, json=make_context_response(descendants))
        )
        comments = await fetcher.fetch_replies(STATUS_ID, "slot_001")

    assert len(comments) == 2
    handles = {c.author_handle for c in comments}
    assert "alice" in handles
    assert "bob" in handles


@pytest.mark.asyncio
async def test_fetch_replies_walks_nested_threads():
    """Nested replies-to-replies must be ingested too (regression test)."""
    fetcher = make_fetcher()
    descendants = [
        make_status("aaa", STATUS_ID, "Direct reply", "alice", account_id="100"),
        make_status("bbb", "aaa", "Nested reply to alice", "charlie", account_id="300"),
    ]

    async with respx.mock() as mock:
        mock_verify(mock)
        mock.get(CONTEXT_URL).mock(
            return_value=httpx.Response(200, json=make_context_response(descendants))
        )
        comments = await fetcher.fetch_replies(STATUS_ID, "slot_001")

    handles = {c.author_handle for c in comments}
    assert handles == {"alice", "charlie"}


@pytest.mark.asyncio
async def test_fetch_replies_skips_self_posts():
    """Alexa's own replies must not be re-ingested as comments to reply to."""
    fetcher = make_fetcher()
    descendants = [
        make_status("aaa", STATUS_ID, "alice's question", "alice", account_id="100"),
        make_status("bbb", "aaa", "Alexa's reply", "alexa_pavlova", account_id=SELF_ID),
        make_status("ccc", "bbb", "dave reacts to Alexa", "dave", account_id="400"),
    ]

    async with respx.mock() as mock:
        mock_verify(mock)
        mock.get(CONTEXT_URL).mock(
            return_value=httpx.Response(200, json=make_context_response(descendants))
        )
        comments = await fetcher.fetch_replies(STATUS_ID, "slot_001")

    handles = {c.author_handle for c in comments}
    assert handles == {"alice", "dave"}, "should include nested non-self replies but skip Alexa's own"


@pytest.mark.asyncio
async def test_fetch_replies_strips_html():
    fetcher = make_fetcher()
    descendants = [
        make_status("aaa", STATUS_ID, "Hello <b>world</b>", "dave"),
    ]

    async with respx.mock() as mock:
        mock_verify(mock)
        mock.get(CONTEXT_URL).mock(
            return_value=httpx.Response(200, json=make_context_response(descendants))
        )
        comments = await fetcher.fetch_replies(STATUS_ID, "slot_001")

    assert "<" not in comments[0].content
    assert "Hello" in comments[0].content
    assert "world" in comments[0].content


@pytest.mark.asyncio
async def test_fetch_replies_returns_empty_on_no_descendants():
    fetcher = make_fetcher()

    async with respx.mock() as mock:
        mock_verify(mock)
        mock.get(CONTEXT_URL).mock(
            return_value=httpx.Response(200, json=make_context_response([]))
        )
        comments = await fetcher.fetch_replies(STATUS_ID, "slot_001")

    assert comments == []


@pytest.mark.asyncio
async def test_fetch_replies_skips_empty_content():
    fetcher = make_fetcher()
    descendants = [
        make_status("aaa", STATUS_ID, "", "spambot"),  # empty after HTML strip
        make_status("bbb", STATUS_ID, "Real content", "alice"),
    ]

    async with respx.mock() as mock:
        mock_verify(mock)
        mock.get(CONTEXT_URL).mock(
            return_value=httpx.Response(200, json=make_context_response(descendants))
        )
        comments = await fetcher.fetch_replies(STATUS_ID, "slot_001")

    assert len(comments) == 1
    assert comments[0].author_handle == "alice"


@pytest.mark.asyncio
async def test_fetch_replies_sets_correct_fields():
    fetcher = make_fetcher()
    descendants = [
        make_status("aaa", STATUS_ID, "Nice post", "eve@fosstodon.org"),
    ]

    async with respx.mock() as mock:
        mock_verify(mock)
        mock.get(CONTEXT_URL).mock(
            return_value=httpx.Response(200, json=make_context_response(descendants))
        )
        comments = await fetcher.fetch_replies(STATUS_ID, "slot_001")

    c = comments[0]
    assert c.platform == "mastodon"
    assert c.comment_id == "mastodon:aaa"
    assert c.post_slot_id == "slot_001"
    assert c.in_reply_to_id == STATUS_ID
    assert c.bluesky_cid is None
