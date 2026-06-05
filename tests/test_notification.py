"""Tests for services/notification.py — written before implementation (TDD)."""
import pytest
import httpx
from datetime import datetime, timezone
from config.schemas import RawStory, Post, Comment, PendingReply


def make_post(slot_id: str = "slot_001", image_path=None) -> Post:
    story = RawStory(
        id="hn_1",
        title="Rust wins benchmarks",
        url="https://example.com/rust",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )
    return Post(
        slot_id=slot_id,
        profile="alexa",
        raw_story=story,
        refined_text="Rust. Still fast. Who knew.",
        image_prompt="terminal with rust code",
        image_path=image_path,
        scheduled_at=datetime(2026, 4, 12, 9, 0, tzinfo=timezone.utc),
        status="PENDING",
    )


MOCK_SEND_RESPONSE = {"ok": True, "result": {"message_id": 42}}
MOCK_UPDATES_RESPONSE = {
    "ok": True,
    "result": [
        {
            "update_id": 1001,
            "callback_query": {
                "id": "cbq1",
                "data": "APPROVE:slot_001",
                "message": {"message_id": 42, "chat": {"id": 12345}},
            },
        }
    ],
}


@pytest.mark.asyncio
async def test_send_approval_request_no_image_sends_message():
    from services.notification import TelegramNotifier
    import respx

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")
    post = make_post(image_path=None)  # no image → sendMessage

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("https://api.telegram.org/bottest_token/sendMessage").mock(
            return_value=httpx.Response(200, json=MOCK_SEND_RESPONSE)
        )
        await notifier.send_approval_request(post)


@pytest.mark.asyncio
async def test_send_approval_request_with_image_sends_photo(tmp_path):
    from services.notification import TelegramNotifier
    import respx

    img = tmp_path / "img.png"
    img.write_bytes(b"PNG")

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")
    post = make_post(image_path=str(img))  # has image → sendPhoto

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("https://api.telegram.org/bottest_token/sendPhoto").mock(
            return_value=httpx.Response(200, json=MOCK_SEND_RESPONSE)
        )
        await notifier.send_approval_request(post)


@pytest.mark.asyncio
async def test_send_approval_request_image_path_set_but_missing_falls_back():
    """If image_path is set but file no longer exists, fall back to sendMessage."""
    from services.notification import TelegramNotifier
    import respx

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")
    post = make_post(image_path="/tmp/definitely_does_not_exist_abc123.png")

    async with respx.mock(assert_all_called=False) as mock:
        msg_route = mock.post("https://api.telegram.org/bottest_token/sendMessage").mock(
            return_value=httpx.Response(200, json=MOCK_SEND_RESPONSE)
        )
        photo_route = mock.post("https://api.telegram.org/bottest_token/sendPhoto").mock(
            return_value=httpx.Response(200, json=MOCK_SEND_RESPONSE)
        )
        await notifier.send_approval_request(post)

    assert msg_route.called, "sendMessage should be called when image file is missing"
    assert not photo_route.called, "sendPhoto should NOT be called when image file is missing"


@pytest.mark.asyncio
async def test_answer_callback_calls_telegram():
    from services.notification import TelegramNotifier
    import respx

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("https://api.telegram.org/bottest_token/answerCallbackQuery").mock(
            return_value=httpx.Response(200, json={"ok": True, "result": True})
        )
        await notifier.answer_callback("cbq_123", text="Approved ✅")


@pytest.mark.asyncio
async def test_parse_callback_approve():
    from services.notification import TelegramNotifier

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")
    update = MOCK_UPDATES_RESPONSE["result"][0]
    payload = notifier._parse_callback(update)

    assert payload is not None
    assert payload.action == "APPROVE"
    assert payload.slot_id == "slot_001"
    assert payload.callback_query_id == "cbq1"


@pytest.mark.asyncio
async def test_parse_callback_returns_none_for_non_callback():
    from services.notification import TelegramNotifier

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")
    payload = notifier._parse_callback({"update_id": 999, "message": {"text": "hello"}})
    assert payload is None


@pytest.mark.asyncio
async def test_send_reply_approval_request_sends_message():
    """send_reply_approval_request must send a Telegram message (no photo)."""
    from services.notification import TelegramNotifier
    import respx

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")

    comment = Comment(
        comment_id="mastodon:111",
        platform="mastodon",
        post_slot_id="slot_001",
        author_handle="bob@fosstodon.org",
        content="Great post about Rust!",
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
        in_reply_to_id="999",
    )
    reply = PendingReply(
        reply_id="uuid-abc",
        comment_id="mastodon:111",
        post_slot_id="slot_001",
        platform="mastodon",
        reply_text="Thanks. Rust is just correct.",
        created_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )

    async with respx.mock(assert_all_called=False) as mock:
        route = mock.post("https://api.telegram.org/bottest_token/sendMessage").mock(
            return_value=httpx.Response(200, json=MOCK_SEND_RESPONSE)
        )
        await notifier.send_reply_approval_request(reply, comment, post_text="Rust is fast.")

    assert route.called


@pytest.mark.asyncio
async def test_send_reply_approval_request_includes_reply_id_in_callback():
    """The inline keyboard callback_data must include the reply_id."""
    from services.notification import TelegramNotifier
    import respx, json as _json

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")

    comment = Comment(
        comment_id="mastodon:222",
        platform="mastodon",
        post_slot_id="slot_002",
        author_handle="alice@mastodon.social",
        content="Interesting",
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
        in_reply_to_id="888",
    )
    reply = PendingReply(
        reply_id="my-unique-reply-id",
        comment_id="mastodon:222",
        post_slot_id="slot_002",
        platform="mastodon",
        reply_text="Indeed.",
        created_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )

    captured_bodies = []

    def capture(request):
        captured_bodies.append(_json.loads(request.content))
        return httpx.Response(200, json=MOCK_SEND_RESPONSE)

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("https://api.telegram.org/bottest_token/sendMessage").mock(side_effect=capture)
        await notifier.send_reply_approval_request(reply, comment, post_text="Some post")

    assert len(captured_bodies) == 1
    body = captured_bodies[0]
    markup = _json.loads(body["reply_markup"])
    buttons = [btn for row in markup["inline_keyboard"] for btn in row]
    callback_datas = {btn["callback_data"] for btn in buttons}
    assert "REPLY_APPROVE:my-unique-reply-id" in callback_datas
    assert "REPLY_CANCEL:my-unique-reply-id" in callback_datas


@pytest.mark.asyncio
async def test_send_reply_approval_request_includes_spanish_preview():
    """Spanish preview is appended to the message when provided."""
    from services.notification import TelegramNotifier
    import respx, json as _json

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")

    comment = Comment(
        comment_id="mastodon:333",
        platform="mastodon",
        post_slot_id="slot_003",
        author_handle="user@mastodon.social",
        content="Cool",
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
        in_reply_to_id="777",
    )
    reply = PendingReply(
        reply_id="reply-es-test",
        comment_id="mastodon:333",
        post_slot_id="slot_003",
        platform="mastodon",
        reply_text="Thanks, lifetimes rock.",
        created_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )

    captured_bodies = []

    def capture(request):
        captured_bodies.append(_json.loads(request.content))
        return httpx.Response(200, json=MOCK_SEND_RESPONSE)

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("https://api.telegram.org/bottest_token/sendMessage").mock(side_effect=capture)
        await notifier.send_reply_approval_request(
            reply, comment, post_text="Some post", spanish_preview="Gracias, los lifetimes molan."
        )

    body = captured_bodies[0]
    assert "Gracias, los lifetimes molan." in body["text"]


@pytest.mark.asyncio
async def test_send_reply_approval_request_escapes_html_and_uses_html_parse_mode():
    """User content with Markdown-special chars must be HTML-escaped; parse_mode must be HTML."""
    from services.notification import TelegramNotifier
    import respx, json as _json

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")

    comment = Comment(
        comment_id="mastodon:xyz",
        platform="mastodon",
        post_slot_id="slot_001",
        author_handle="<script>evil</script>",
        content="*bold* _italic_ & <tag>",
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
        in_reply_to_id="111",
    )
    reply = PendingReply(
        reply_id="reply-escape-test",
        comment_id="mastodon:xyz",
        post_slot_id="slot_001",
        platform="mastodon",
        reply_text="No > worries & stuff",
        created_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )

    captured = []

    def capture(request):
        captured.append(_json.loads(request.content))
        return httpx.Response(200, json=MOCK_SEND_RESPONSE)

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("https://api.telegram.org/bottest_token/sendMessage").mock(side_effect=capture)
        await notifier.send_reply_approval_request(reply, comment, post_text="A <post> & more")

    assert len(captured) == 1
    body = captured[0]
    assert body["parse_mode"] == "HTML"
    text = body["text"]
    # HTML special chars must be escaped; * and _ are fine in HTML mode
    assert "<script>" not in text
    assert "&lt;script&gt;" in text
    assert "&amp;" in text
    assert "&lt;tag&gt;" in text
    assert "No &gt; worries &amp; stuff" in text
    assert "A &lt;post&gt; &amp; more" in text


def test_build_caption_with_absurdly_long_url_does_not_crash_and_fits_1024():
    """When URL alone exceeds the 1024 budget, _build_caption must clamp instead of going negative."""
    from services.notification import TelegramNotifier
    from config.schemas import RawStory, Post
    from datetime import datetime, timezone

    story = RawStory(
        id="x",
        title="Giant URL test",
        url="https://example.com/" + ("x" * 5000),
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 17, tzinfo=timezone.utc),
    )
    post = Post(
        slot_id="slot_long_url",
        profile="alexa",
        raw_story=story,
        refined_text="Body text that would normally appear here.",
        image_prompt="p",
        image_path=None,
        scheduled_at=datetime(2026, 4, 17, 9, tzinfo=timezone.utc),
        status="PENDING",
    )
    notifier = TelegramNotifier(bot_token="t", chat_id="1")
    caption, _ = notifier._build_caption(post)
    assert len(caption) <= 1024


@pytest.mark.asyncio
async def test_send_reply_approval_request_truncates_over_4096_chars():
    """A comment content longer than Telegram's 4096-char sendMessage limit must be truncated."""
    from services.notification import TelegramNotifier
    import respx, json as _json

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")

    long_content = "x" * 8000  # far exceeds 4096
    comment = Comment(
        comment_id="mastodon:xyz",
        platform="mastodon",
        post_slot_id="slot_001",
        author_handle="alice",
        content=long_content,
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
        in_reply_to_id="111",
    )
    reply = PendingReply(
        reply_id="reply-trunc-test",
        comment_id="mastodon:xyz",
        post_slot_id="slot_001",
        platform="mastodon",
        reply_text="Short reply.",
        created_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )

    captured = []

    def capture(request):
        captured.append(_json.loads(request.content))
        return httpx.Response(200, json=MOCK_SEND_RESPONSE)

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("https://api.telegram.org/bottest_token/sendMessage").mock(side_effect=capture)
        await notifier.send_reply_approval_request(reply, comment, post_text="A post.")

    assert len(captured) == 1
    assert len(captured[0]["text"]) <= 4096


@pytest.mark.asyncio
async def test_listen_reconnects_on_error(monkeypatch):
    """Listener should not die permanently on a network error."""
    from services.notification import TelegramNotifier
    import respx, asyncio

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")
    notifier._last_update_id = 0

    call_count = 0

    async def run_one_iteration():
        """Collect one yielded callback then stop."""
        async for cb in notifier.listen_for_callbacks():
            return cb

    async with respx.mock(assert_all_called=False) as mock:
        # First call: network error; second call: returns a valid update
        mock.get("https://api.telegram.org/bottest_token/getUpdates").mock(
            side_effect=[
                httpx.NetworkError("timeout"),
                httpx.Response(200, json=MOCK_UPDATES_RESPONSE),
            ]
        )
        # We need to limit the loop — patch asyncio.sleep to avoid real delay
        monkeypatch.setattr("services.notification.asyncio.sleep", AsyncMock := __import__("unittest.mock", fromlist=["AsyncMock"]).AsyncMock(return_value=None))
        result = await asyncio.wait_for(run_one_iteration(), timeout=5.0)

    assert result.slot_id == "slot_001"


@pytest.mark.asyncio
async def test_send_approval_request_retries_on_telegram_failure(monkeypatch):
    """Telegram briefly down → retry per TELEGRAM_RETRY_BACKOFF_SECONDS, then succeed."""
    from services.notification import TelegramNotifier, TELEGRAM_RETRY_BACKOFF_SECONDS
    from unittest.mock import AsyncMock
    import respx

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")
    post = make_post(image_path=None)

    sleep_mock = AsyncMock(return_value=None)
    monkeypatch.setattr("services.notification.asyncio.sleep", sleep_mock)

    async with respx.mock(assert_all_called=False) as mock:
        route = mock.post("https://api.telegram.org/bottest_token/sendMessage").mock(
            side_effect=[
                httpx.ConnectError("telegram down"),
                httpx.Response(200, json=MOCK_SEND_RESPONSE),
            ]
        )
        await notifier.send_approval_request(post)

    assert route.call_count == 2
    sleep_mock.assert_awaited_once_with(TELEGRAM_RETRY_BACKOFF_SECONDS[0])


@pytest.mark.asyncio
async def test_send_reply_approval_request_retries_on_telegram_failure(monkeypatch):
    from services.notification import TelegramNotifier, TELEGRAM_RETRY_BACKOFF_SECONDS
    from unittest.mock import AsyncMock
    import respx

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")
    comment = Comment(
        comment_id="mastodon:1",
        platform="mastodon",
        post_slot_id="slot_x",
        author_handle="bob",
        content="hi",
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
        in_reply_to_id="999",
    )
    reply = PendingReply(
        reply_id="r1",
        comment_id="mastodon:1",
        post_slot_id="slot_x",
        platform="mastodon",
        reply_text="hi back",
        created_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )

    sleep_mock = AsyncMock(return_value=None)
    monkeypatch.setattr("services.notification.asyncio.sleep", sleep_mock)

    async with respx.mock(assert_all_called=False) as mock:
        route = mock.post("https://api.telegram.org/bottest_token/sendMessage").mock(
            side_effect=[
                httpx.ConnectError("telegram down"),
                httpx.ConnectError("still down"),
                httpx.Response(200, json=MOCK_SEND_RESPONSE),
            ]
        )
        await notifier.send_reply_approval_request(reply, comment, post_text="post")

    assert route.call_count == 3
    assert sleep_mock.await_count == 2
    sleep_mock.assert_any_await(TELEGRAM_RETRY_BACKOFF_SECONDS[0])
    sleep_mock.assert_any_await(TELEGRAM_RETRY_BACKOFF_SECONDS[1])


@pytest.mark.asyncio
async def test_answer_callback_swallows_errors():
    """answer_callback never raises — HTTP errors are logged and swallowed."""
    from services.notification import TelegramNotifier
    import respx

    notifier = TelegramNotifier(bot_token="test_token", chat_id="12345")

    async with respx.mock(assert_all_called=False) as mock:
        route = mock.post("https://api.telegram.org/bottest_token/answerCallbackQuery").mock(
            side_effect=httpx.ConnectError("telegram down"),
        )
        # Must not raise even on persistent failure
        await notifier.answer_callback("cbq_xyz", text="hi")

    assert route.call_count == 1
