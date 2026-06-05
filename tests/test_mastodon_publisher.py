"""Tests for social/mastodon_publisher.py — written before implementation (TDD)."""
import pytest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
import httpx
import respx
from config.schemas import RawStory, Post, ProfileConfig, PublishResult, PendingReply, ReplyContext


def make_profile() -> ProfileConfig:
    return ProfileConfig(
        name="AlexaPavlova",
        handle="@alexa_pavlova",
        location="Berlin, Germany",
        lora={"name": "41ex4_p4v10v4", "trigger_word": "41ex4_p4v10v4", "weight": 0.3},
        image_dimensions="1024x1024",
        system_prompt_template="system_prompt.j2",
        mood_templates={"tech": "tech_critique.j2", "personal": "lifestyle.j2", "raw": "raw_thought.j2"},
        banned_topics=[],
        daily_slots=8,
        slot_distribution={"tech": 5, "personal": 2, "raw": 1},
        posting_windows=[{"start": "09:00", "end": "10:30"}],
    )


def make_post(
    slot_id: str = "slot_001",
    image_path: str = "/tmp/test.png",
    mastodon_text: str | None = None,
) -> Post:
    story = RawStory(
        id="hn_1",
        title="Rust wins",
        url="https://example.com/rust",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
    )
    return Post(
        slot_id=slot_id,
        profile="alexa",
        raw_story=story,
        refined_text="Rust. Still fast. #rustlang",
        mastodon_text=mastodon_text,
        image_prompt="terminal dark",
        image_path=image_path,
        scheduled_at=datetime(2026, 4, 12, 9, 0, tzinfo=timezone.utc),
        status="APPROVED",
    )


INSTANCE_URL = "https://fosstodon.org"
MEDIA_RESPONSE = {"id": "112233445566"}
STATUS_RESPONSE = {"id": "998877665544", "url": f"{INSTANCE_URL}/@alexa_pavlova/998877665544"}


def make_publisher(is_published: bool = False):
    from social.mastodon_publisher import MastodonPublisher
    mem = AsyncMock()
    mem.is_published = AsyncMock(return_value=is_published)
    pub = MastodonPublisher.__new__(MastodonPublisher)
    pub.instance_url = INSTANCE_URL
    pub.access_token = "test-token"
    pub.memory_service = mem
    pub.profile = make_profile()
    return pub


@pytest.mark.asyncio
async def test_publish_returns_mastodon_url(tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))

    publisher = make_publisher()

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v2/media").mock(
            return_value=httpx.Response(200, json=MEDIA_RESPONSE)
        )
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(
            return_value=httpx.Response(200, json=STATUS_RESPONSE)
        )
        result = await publisher.publish(post)

    assert isinstance(result, PublishResult)
    assert "998877665544" in result.url


@pytest.mark.asyncio
async def test_publish_uses_mastodon_text_over_refined(tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img), mastodon_text="Mastodon-specific text #foss")

    publisher = make_publisher()
    captured_bodies = []

    def capture(request):
        import json
        try:
            captured_bodies.append(json.loads(request.content))
        except Exception:
            pass
        return httpx.Response(200, json=STATUS_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v2/media").mock(
            return_value=httpx.Response(200, json=MEDIA_RESPONSE)
        )
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(side_effect=capture)
        await publisher.publish(post)

    assert any("Mastodon-specific text" in str(body) for body in captured_bodies)


@pytest.mark.asyncio
async def test_publish_falls_back_to_refined_text(tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img), mastodon_text=None)

    publisher = make_publisher()
    captured_bodies = []

    def capture(request):
        import json
        try:
            captured_bodies.append(json.loads(request.content))
        except Exception:
            pass
        return httpx.Response(200, json=STATUS_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v2/media").mock(
            return_value=httpx.Response(200, json=MEDIA_RESPONSE)
        )
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(side_effect=capture)
        await publisher.publish(post)

    assert any("Rust. Still fast." in str(body) for body in captured_bodies)


@pytest.mark.asyncio
async def test_publish_text_only_succeeds():
    post = make_post(image_path=None)
    publisher = make_publisher()

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(
            return_value=httpx.Response(200, json=STATUS_RESPONSE)
        )
        result = await publisher.publish(post)

    assert "998877665544" in result.url


@pytest.mark.asyncio
async def test_publish_retries_on_http_error(tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))

    publisher = make_publisher()
    call_count = 0

    def flaky_media(request):
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            return httpx.Response(500, text="Server Error")
        return httpx.Response(200, json=MEDIA_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v2/media").mock(side_effect=flaky_media)
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(
            return_value=httpx.Response(200, json=STATUS_RESPONSE)
        )
        result = await publisher.publish(post)

    assert call_count == 2
    assert "998877665544" in result.url


@pytest.mark.asyncio
async def test_publish_aborts_if_already_published(tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))

    publisher = make_publisher(is_published=True)

    with pytest.raises(RuntimeError, match="already published"):
        await publisher.publish(post)


@pytest.mark.asyncio
async def test_publish_sets_last_published_platform_id(tmp_path):
    """PublishResult.platform_id should contain the Mastodon status ID."""
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))
    publisher = make_publisher()

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v2/media").mock(
            return_value=httpx.Response(200, json=MEDIA_RESPONSE)
        )
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(
            return_value=httpx.Response(200, json=STATUS_RESPONSE)
        )
        result = await publisher.publish(post)

    assert result.platform_id == "998877665544"


@pytest.mark.asyncio
async def test_publish_reply_sends_correct_request():
    publisher = make_publisher()
    captured = []

    def capture(request):
        import json
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=STATUS_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(side_effect=capture)
        reply = PendingReply(
            reply_id="r1", comment_id="c1", post_slot_id="s1",
            platform="mastodon", reply_text="Good point.", status="APPROVED",
            created_at=datetime.now(timezone.utc),
        )
        ctx = ReplyContext(root_uri="777888999", parent_uri="777888999")
        result = await publisher.publish_reply(reply, ctx)

    assert len(captured) == 1
    assert captured[0]["status"] == "Good point."
    assert captured[0]["in_reply_to_id"] == "777888999"
    assert "998877665544" in result.url


@pytest.mark.asyncio
async def test_publish_retries_on_connect_error(tmp_path):
    """ConnectError (not just HTTPStatusError) must trigger a retry."""
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))

    publisher = make_publisher()
    call_count = 0

    def flaky_media(request):
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json=MEDIA_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v2/media").mock(side_effect=flaky_media)
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(
            return_value=httpx.Response(200, json=STATUS_RESPONSE)
        )
        result = await publisher.publish(post)

    assert call_count == 2
    assert "998877665544" in result.url


@pytest.mark.asyncio
async def test_publish_reply_raises_on_http_error():
    publisher = make_publisher()

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(
            return_value=httpx.Response(422, json={"error": "Unprocessable"})
        )
        reply = PendingReply(
            reply_id="r1", comment_id="c1", post_slot_id="s1",
            platform="mastodon", reply_text="Reply text", status="APPROVED",
            created_at=datetime.now(timezone.utc),
        )
        ctx = ReplyContext(root_uri="111", parent_uri="111")
        with pytest.raises(httpx.HTTPStatusError):
            await publisher.publish_reply(reply, ctx)


@pytest.mark.asyncio
async def test_publish_reply_retries_on_connect_error():
    """publish_reply must retry on transient ConnectError."""
    publisher = make_publisher()
    call_count = 0

    def flaky_status(request):
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json=STATUS_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(side_effect=flaky_status)
        reply = PendingReply(
            reply_id="r1", comment_id="c1", post_slot_id="s1",
            platform="mastodon", reply_text="Thanks!", status="APPROVED",
            created_at=datetime.now(timezone.utc),
        )
        ctx = ReplyContext(root_uri="999", parent_uri="999")
        result = await publisher.publish_reply(reply, ctx)

    assert call_count == 2
    assert "998877665544" in result.url


@pytest.mark.asyncio
async def test_publish_falls_back_to_text_when_image_missing():
    """Missing image file must not crash publish — falls back to text-only."""
    post = make_post(image_path="/nonexistent/image.png")
    publisher = make_publisher()

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(
            return_value=httpx.Response(200, json=STATUS_RESPONSE)
        )
        result = await publisher.publish(post)

    assert "998877665544" in result.url


@pytest.mark.asyncio
async def test_media_upload_polls_when_processing(tmp_path):
    """202 from /api/v2/media must trigger polling /api/v1/media/{id} until 200."""
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))
    publisher = make_publisher()

    poll_count = 0

    def poll_media(request):
        nonlocal poll_count
        poll_count += 1
        if poll_count < 2:
            return httpx.Response(206, json=MEDIA_RESPONSE)
        return httpx.Response(200, json=MEDIA_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v2/media").mock(
            return_value=httpx.Response(202, json=MEDIA_RESPONSE)
        )
        mock.get(f"{INSTANCE_URL}/api/v1/media/112233445566").mock(side_effect=poll_media)
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(
            return_value=httpx.Response(200, json=STATUS_RESPONSE)
        )
        result = await publisher.publish(post)

    assert poll_count == 2
    assert "998877665544" in result.url


@pytest.mark.asyncio
async def test_publish_sets_language_and_visibility():
    """Status payload must include language=en and visibility=public."""
    post = make_post(image_path=None)
    publisher = make_publisher()
    captured = []

    def capture_status(request):
        import json
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=STATUS_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{INSTANCE_URL}/api/v1/statuses").mock(side_effect=capture_status)
        await publisher.publish(post)

    assert captured[0]["language"] == "en"
    assert captured[0]["visibility"] == "public"
