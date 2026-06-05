"""Tests for social/bluesky_publisher.py — written before implementation (TDD)."""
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
    bluesky_text: str | None = None,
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
        refined_text="Rust. Still fast.",
        bluesky_text=bluesky_text,
        image_prompt="terminal dark",
        image_path=image_path,
        scheduled_at=datetime(2026, 4, 12, 9, 0, tzinfo=timezone.utc),
        status="APPROVED",
    )


BSKY_BASE = "https://bsky.social/xrpc"
HANDLE = "alexa_pavlova.bsky.social"
SESSION_RESPONSE = {
    "accessJwt": "jwt-token-abc",
    "did": "did:plc:abc123",
}
BLOB_RESPONSE = {
    "blob": {"$type": "blob", "ref": {"$link": "bafyxyz"}, "mimeType": "image/png", "size": 1024}
}
RECORD_RESPONSE = {
    "uri": f"at://did:plc:abc123/app.bsky.feed.post/3abc123",
    "cid": "bafycid123",
}


def make_publisher(is_published: bool = False):
    from social.bluesky_publisher import BlueskyPublisher
    mem = AsyncMock()
    mem.is_published = AsyncMock(return_value=is_published)
    pub = BlueskyPublisher.__new__(BlueskyPublisher)
    pub.handle = HANDLE
    pub.app_password = "test-password"
    pub.memory_service = mem
    return pub


@pytest.mark.asyncio
async def test_publish_returns_bsky_url(tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))

    publisher = make_publisher()

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(
            return_value=httpx.Response(200, json=BLOB_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(
            return_value=httpx.Response(200, json=RECORD_RESPONSE)
        )
        result = await publisher.publish(post)

    assert "bsky.app" in result.url
    assert "3abc123" in result.url


@pytest.mark.asyncio
async def test_publish_uses_bluesky_text_over_refined(tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img), bluesky_text="Bluesky-specific take")

    publisher = make_publisher()
    captured_bodies = []

    def capture_record(request):
        import json
        try:
            captured_bodies.append(json.loads(request.content))
        except Exception:
            pass
        return httpx.Response(200, json=RECORD_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(
            return_value=httpx.Response(200, json=BLOB_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(side_effect=capture_record)
        result = await publisher.publish(post)

    assert "bsky.app" in result.url
    assert any("Bluesky-specific take" in str(body) for body in captured_bodies)


@pytest.mark.asyncio
async def test_publish_falls_back_to_refined_text(tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img), bluesky_text=None)

    publisher = make_publisher()
    captured_bodies = []

    def capture_record(request):
        import json
        try:
            captured_bodies.append(json.loads(request.content))
        except Exception:
            pass
        return httpx.Response(200, json=RECORD_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(
            return_value=httpx.Response(200, json=BLOB_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(side_effect=capture_record)
        result = await publisher.publish(post)

    assert "bsky.app" in result.url
    assert any("Rust. Still fast." in str(body) for body in captured_bodies)


@pytest.mark.asyncio
async def test_publish_text_only_succeeds():
    post = make_post(image_path=None)
    publisher = make_publisher()

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(
            return_value=httpx.Response(200, json=RECORD_RESPONSE)
        )
        result = await publisher.publish(post)

    assert "bsky.app" in result.url


@pytest.mark.asyncio
async def test_publish_sets_last_published_platform_id(tmp_path):
    """PublishResult.platform_id should contain the Bluesky URI."""
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))
    publisher = make_publisher()

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(
            return_value=httpx.Response(200, json=BLOB_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(
            return_value=httpx.Response(200, json=RECORD_RESPONSE)
        )
        result = await publisher.publish(post)

    assert result.platform_id == RECORD_RESPONSE["uri"]


@pytest.mark.asyncio
async def test_publish_sets_cid_in_extra(tmp_path):
    """PublishResult.extra should contain the Bluesky CID."""
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))
    publisher = make_publisher()

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(
            return_value=httpx.Response(200, json=BLOB_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(
            return_value=httpx.Response(200, json=RECORD_RESPONSE)
        )
        result = await publisher.publish(post)

    assert result.cid == RECORD_RESPONSE["cid"]


@pytest.mark.asyncio
async def test_publish_retries_on_http_error(tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))

    publisher = make_publisher()
    session_call_count = 0

    def flaky_session(request):
        nonlocal session_call_count
        session_call_count += 1
        if session_call_count < 2:
            return httpx.Response(500, text="Server Error")
        return httpx.Response(200, json=SESSION_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(side_effect=flaky_session)
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(
            return_value=httpx.Response(200, json=BLOB_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(
            return_value=httpx.Response(200, json=RECORD_RESPONSE)
        )
        result = await publisher.publish(post)

    assert session_call_count == 2
    assert "bsky.app" in result.url


@pytest.mark.asyncio
async def test_session_refreshed_on_auth_error(tmp_path):
    """A 401 on createRecord should trigger a session refresh and retry."""
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))

    publisher = make_publisher()
    session_calls = 0

    def count_session(request):
        nonlocal session_calls
        session_calls += 1
        return httpx.Response(200, json=SESSION_RESPONSE)

    def flaky_record(request):
        nonlocal session_calls
        if session_calls < 2:
            return httpx.Response(401, json={"error": "AuthRequired"})
        return httpx.Response(200, json=RECORD_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(side_effect=count_session)
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(
            return_value=httpx.Response(200, json=BLOB_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(side_effect=flaky_record)
        result = await publisher.publish(post)

    # Session must have been called twice (initial + refresh)
    assert session_calls == 2
    assert "bsky.app" in result.url


@pytest.mark.asyncio
async def test_publish_retries_on_connect_error(tmp_path):
    """ConnectError (not just HTTPStatusError) must trigger a retry."""
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))

    publisher = make_publisher()
    blob_call_count = 0

    def flaky_blob(request):
        nonlocal blob_call_count
        blob_call_count += 1
        if blob_call_count < 2:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json=BLOB_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(side_effect=flaky_blob)
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(
            return_value=httpx.Response(200, json=RECORD_RESPONSE)
        )
        result = await publisher.publish(post)

    assert blob_call_count == 2
    assert "bsky.app" in result.url


@pytest.mark.asyncio
async def test_alt_text_uses_image_prompt(tmp_path):
    """image_prompt must be sent as alt text for the embedded image."""
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img))
    post = post.model_copy(update={"image_prompt": "dark terminal screenshot"})
    publisher = make_publisher()
    captured = []

    def capture_record(request):
        import json
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=RECORD_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(
            return_value=httpx.Response(200, json=BLOB_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(side_effect=capture_record)
        await publisher.publish(post)

    images = captured[0]["record"]["embed"]["images"]
    assert images[0]["alt"] == "dark terminal screenshot"


@pytest.mark.asyncio
async def test_oversize_image_is_reencoded(tmp_path):
    """Images over 950 KB must be reencoded to JPEG before upload."""
    from PIL import Image as PILImage
    img_path = tmp_path / "big.png"
    # Gradient: easily JPEG-compressed but stored large as uncompressed PNG
    pixels = bytearray()
    for y in range(1000):
        for x in range(1000):
            pixels += bytes([x % 256, y % 256, (x + y) % 256])
    large_img = PILImage.frombytes("RGB", (1000, 1000), bytes(pixels))
    # Save without compression so the PNG is definitely >950 KB
    large_img.save(str(img_path), format="PNG", compress_level=0)

    post = make_post(image_path=str(img_path))
    publisher = make_publisher()
    uploaded_content = []

    def capture_blob(request):
        uploaded_content.append(request.content)
        return httpx.Response(200, json=BLOB_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(side_effect=capture_blob)
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(
            return_value=httpx.Response(200, json=RECORD_RESPONSE)
        )
        result = await publisher.publish(post)

    # Verify reencoded bytes were uploaded (smaller than original PNG)
    original_size = img_path.stat().st_size
    uploaded_size = len(uploaded_content[0])
    assert uploaded_size < original_size
    assert "bsky.app" in result.url


@pytest.mark.asyncio
async def test_publish_reply_retries_on_connect_error():
    """publish_reply must retry on transient ConnectError."""
    publisher = make_publisher()
    call_count = 0

    def flaky_session(request):
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json=SESSION_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(side_effect=flaky_session)
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(
            return_value=httpx.Response(200, json=RECORD_RESPONSE)
        )
        reply = PendingReply(
            reply_id="r1", comment_id="c1", post_slot_id="s1",
            platform="bluesky", reply_text="Agreed!", status="APPROVED",
            created_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
        )
        ctx = ReplyContext(
            root_uri="at://did/post/root", root_cid="bafy-root",
            parent_uri="at://did/post/root", parent_cid="bafy-root",
        )
        result = await publisher.publish_reply(reply, ctx)

    assert call_count == 2
    assert "bsky.app" in result.url


@pytest.mark.asyncio
async def test_publish_falls_back_to_text_when_image_missing():
    """Missing image file must not crash publish — falls back to text-only."""
    post = make_post(image_path="/nonexistent/image.png")
    publisher = make_publisher()

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(
            return_value=httpx.Response(200, json=RECORD_RESPONSE)
        )
        result = await publisher.publish(post)

    assert "bsky.app" in result.url


@pytest.mark.asyncio
async def test_fetch_record_cid_returns_post_cid():
    publisher = make_publisher()
    uri = "at://did:plc:abc123/app.bsky.feed.post/rkey1"
    thread_resp = {"thread": {"post": {"cid": "bafycid-fetched"}}}

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.get(f"{BSKY_BASE}/app.bsky.feed.getPostThread").mock(
            return_value=httpx.Response(200, json=thread_resp)
        )
        cid = await publisher.fetch_record_cid(uri)

    assert cid == "bafycid-fetched"


@pytest.mark.asyncio
async def test_publish_reply_sends_threaded_record():
    publisher = make_publisher()
    captured = []

    def capture_record(request):
        import json
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=RECORD_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(side_effect=capture_record)
        reply = PendingReply(
            reply_id="r1", comment_id="c1", post_slot_id="s1",
            platform="bluesky", reply_text="Good point.", status="APPROVED",
            created_at=datetime(2026, 4, 12, tzinfo=timezone.utc),
        )
        ctx = ReplyContext(
            root_uri="at://did/post/root", root_cid="bafy-root",
            parent_uri="at://did/post/root", parent_cid="bafy-root",
        )
        result = await publisher.publish_reply(reply, ctx)

    assert len(captured) == 1
    record = captured[0]["record"]
    assert record["text"] == "Good point."
    assert record["reply"]["root"]["uri"] == "at://did/post/root"
    assert record["reply"]["parent"]["uri"] == "at://did/post/root"


def test_build_facets_finds_hashtags():
    from social.bluesky_publisher import _build_facets
    facets = _build_facets("rust is great #rustlang")
    assert len(facets) == 1
    assert facets[0]["features"][0]["$type"] == "app.bsky.richtext.facet#tag"
    assert facets[0]["features"][0]["tag"] == "rustlang"
    assert facets[0]["index"]["byteStart"] == len("rust is great ".encode("utf-8"))
    assert facets[0]["index"]["byteEnd"] == len("rust is great #rustlang".encode("utf-8"))


def test_build_facets_finds_urls():
    from social.bluesky_publisher import _build_facets
    facets = _build_facets("read this https://example.com/story now")
    links = [f for f in facets if f["features"][0]["$type"] == "app.bsky.richtext.facet#link"]
    assert len(links) == 1
    assert links[0]["features"][0]["uri"] == "https://example.com/story"


def test_build_facets_uses_byte_offsets_not_codepoints():
    from social.bluesky_publisher import _build_facets
    # "café" = 5 bytes in UTF-8, 4 codepoints
    facets = _build_facets("café #x")
    assert facets[0]["index"]["byteStart"] == len("café ".encode("utf-8"))  # 6
    assert facets[0]["index"]["byteEnd"] == len("café #x".encode("utf-8"))  # 8


@pytest.mark.asyncio
async def test_publish_includes_facets_in_record(tmp_path):
    """createRecord payload must include facets for hashtags + URLs."""
    img = tmp_path / "img.png"
    img.write_bytes(b"fakeimage")
    post = make_post(image_path=str(img), bluesky_text="rust is hot #rustlang https://example.com/r")
    publisher = make_publisher()
    captured = []

    def capture_record(request):
        import json
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=RECORD_RESPONSE)

    async with respx.mock() as mock:
        mock.post(f"{BSKY_BASE}/com.atproto.server.createSession").mock(
            return_value=httpx.Response(200, json=SESSION_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.uploadBlob").mock(
            return_value=httpx.Response(200, json=BLOB_RESPONSE)
        )
        mock.post(f"{BSKY_BASE}/com.atproto.repo.createRecord").mock(side_effect=capture_record)
        await publisher.publish(post)

    facets = captured[0]["record"].get("facets", [])
    types = [f["features"][0]["$type"] for f in facets]
    assert "app.bsky.richtext.facet#tag" in types
    assert "app.bsky.richtext.facet#link" in types
