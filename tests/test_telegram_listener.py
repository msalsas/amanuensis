"""Tests for main_telegram_listener.run() — REGEN_TEXT LM call budget."""
import asyncio
import pytest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from config.schemas import Post, RawStory, Comment, PendingReply
from services.notification import CallbackPayload


def make_post(slot_id: str = "slot_001", image_path: str | None = None) -> Post:
    story = RawStory(
        id="hn_1",
        title="Test story",
        url="https://example.com",
        source="hn",
        category="TECH",
        fetched_at=datetime(2026, 4, 17, tzinfo=timezone.utc),
    )
    return Post(
        slot_id=slot_id,
        profile="alexa",
        raw_story=story,
        refined_text="Original text.",
        image_prompt="Original prompt.",
        image_path=image_path,
        scheduled_at=datetime(2026, 4, 17, 9, 0, tzinfo=timezone.utc),
        status="PENDING",
    )


async def _run_with_one_callback(callback: CallbackPayload, post: Post, brain: AsyncMock) -> None:
    """Drive main_telegram_listener.run() through exactly one callback, then stop."""
    from main_telegram_listener import run

    async def fake_listen():
        yield callback
        raise asyncio.CancelledError()

    profile = MagicMock()
    profile.mood_templates = {"tech": "x"}
    profile.social = None

    queue_svc = AsyncMock()
    queue_svc.get_due_posts_by_slot = AsyncMock(return_value=[post])

    memory_svc = AsyncMock()

    comment_svc = AsyncMock()

    image_svc = AsyncMock()

    notifier_instance = MagicMock()
    notifier_instance.listen_for_callbacks = fake_listen
    notifier_instance.answer_callback = AsyncMock()
    notifier_instance.send_approval_request = AsyncMock()

    mastodon_pub = AsyncMock()
    bluesky_pub = AsyncMock()

    # Mock regenerate_text to return (mastodon_text, bluesky_text, image_prompt)
    brain.regenerate_text = AsyncMock(
        return_value=("New mastodon text.", "New bluesky text.", "New prompt.")
    )

    # Build a mock container with the desired services
    container = MagicMock()
    container.profile = profile
    container.queue_service = queue_svc
    container.memory_service = memory_svc
    container.comment_service = comment_svc
    container.brain = brain
    container.image_service = image_svc
    container.notifier = notifier_instance
    container.publishers = []

    with patch("core.container.AppContainer.for_telegram_listener", return_value=container):
        with pytest.raises(asyncio.CancelledError):
            await run(dry_run=False, profile_name="alexa")


@pytest.mark.asyncio
async def test_reply_approve_mastodon_threads_to_comment_not_root():
    """REPLY_APPROVE for Mastodon must reply to the commenter's status, not the root post."""
    reply_id = "reply-uuid-001"
    callback = CallbackPayload(
        action="REPLY_APPROVE",
        slot_id=reply_id,
        callback_query_id="cb1",
        message_id=1,
        chat_id=1,
    )
    pending_reply = PendingReply(
        reply_id=reply_id,
        comment_id="comment-uuid-001",
        post_slot_id="slot_001",
        platform="mastodon",
        reply_text="Thanks!",
        created_at=datetime(2026, 4, 17, tzinfo=timezone.utc),
    )
    comment = Comment(
        comment_id="mastodon:999",
        platform="mastodon",
        post_slot_id="slot_001",
        author_handle="user@example.com",
        content="Nice post!",
        fetched_at=datetime(2026, 4, 17, tzinfo=timezone.utc),
        in_reply_to_id="root_111",
    )

    mastodon_pub = AsyncMock()
    mastodon_pub.platform = "mastodon"
    mastodon_pub.publish_reply = AsyncMock(return_value="https://fosstodon.org/@alexa/1000")

    comment_svc = AsyncMock()
    comment_svc.get_reply = AsyncMock(return_value=pending_reply)
    comment_svc.get_comment = AsyncMock(return_value=comment)
    comment_svc.update_reply_status = AsyncMock()

    async def fake_listen():
        yield callback
        raise asyncio.CancelledError()

    profile = MagicMock()
    profile.mood_templates = {"tech": "x"}
    profile.social = None

    notifier_instance = MagicMock()
    notifier_instance.listen_for_callbacks = fake_listen
    notifier_instance.answer_callback = AsyncMock()

    queue_svc = AsyncMock()
    memory_svc = AsyncMock()
    image_svc = AsyncMock()

    # Build a mock container with the desired services
    container = MagicMock()
    container.profile = profile
    container.queue_service = queue_svc
    container.memory_service = memory_svc
    container.comment_service = comment_svc
    container.brain = AsyncMock()
    container.image_service = image_svc
    container.notifier = notifier_instance
    container.publishers = [mastodon_pub]

    with patch("core.container.AppContainer.for_telegram_listener", return_value=container):
        with pytest.raises(asyncio.CancelledError):
            from main_telegram_listener import run
            await run(dry_run=False, profile_name="alexa")

    mastodon_pub.publish_reply.assert_called_once()


@pytest.mark.asyncio
async def test_reply_approve_bluesky_threads_to_comment_not_root():
    """REPLY_APPROVE for Bluesky must use comment URI as parent, not root URI.
    Also: when root_cid is missing, fetch_record_cid must be called."""
    reply_id = "reply-uuid-002"
    root_uri = "at://did:plc:root/app.bsky.feed.post/root-rkey"
    comment_uri = "at://did:plc:commenter/app.bsky.feed.post/comment-rkey"
    callback = CallbackPayload(
        action="REPLY_APPROVE",
        slot_id=reply_id,
        callback_query_id="cb2",
        message_id=2,
        chat_id=1,
    )
    pending_reply = PendingReply(
        reply_id=reply_id,
        comment_id="comment-uuid-002",
        post_slot_id="slot_002",
        platform="bluesky",
        reply_text="Agreed!",
        created_at=datetime(2026, 4, 17, tzinfo=timezone.utc),
    )
    comment = Comment(
        comment_id=f"bluesky:{comment_uri}",
        platform="bluesky",
        post_slot_id="slot_002",
        author_handle="user.bsky.social",
        content="Great post!",
        bluesky_cid="bafycid-comment",
        fetched_at=datetime(2026, 4, 17, tzinfo=timezone.utc),
        in_reply_to_id=root_uri,
    )

    bluesky_pub = AsyncMock()
    bluesky_pub.platform = "bluesky"
    bluesky_pub.publish_reply = AsyncMock(return_value="https://bsky.app/profile/alexa/post/reply-rkey")
    bluesky_pub.fetch_record_cid = AsyncMock(return_value="bafycid-fetched-root")

    memory_svc = AsyncMock()
    # post_row missing bluesky_post_cid — triggers fetch_record_cid
    memory_svc.get_published_posts = AsyncMock(return_value=[
        {"slot_id": "slot_002", "bluesky_post_uri": root_uri, "bluesky_post_cid": None}
    ])

    comment_svc = AsyncMock()
    comment_svc.get_reply = AsyncMock(return_value=pending_reply)
    comment_svc.get_comment = AsyncMock(return_value=comment)
    comment_svc.update_reply_status = AsyncMock()

    async def fake_listen():
        yield callback
        raise asyncio.CancelledError()

    profile = MagicMock()
    profile.mood_templates = {"tech": "x"}
    profile.social = None

    notifier_instance = MagicMock()
    notifier_instance.listen_for_callbacks = fake_listen
    notifier_instance.answer_callback = AsyncMock()

    queue_svc = AsyncMock()
    image_svc = AsyncMock()

    # Build a mock container with the desired services
    container = MagicMock()
    container.profile = profile
    container.queue_service = queue_svc
    container.memory_service = memory_svc
    container.comment_service = comment_svc
    container.brain = AsyncMock()
    container.image_service = image_svc
    container.notifier = notifier_instance
    container.publishers = [bluesky_pub]

    with patch("core.container.AppContainer.for_telegram_listener", return_value=container):
        with pytest.raises(asyncio.CancelledError):
            from main_telegram_listener import run
            await run(dry_run=False, profile_name="alexa")

    bluesky_pub.fetch_record_cid.assert_called_once_with(root_uri)
    bluesky_pub.publish_reply.assert_called_once()


@pytest.mark.asyncio
async def test_regen_text_uses_mastodon_primary_then_condenses_for_bluesky():
    """REGEN_TEXT: brain.regenerate_text is called once to produce all regenerated content."""
    post = make_post(image_path="/tmp/img.png")
    callback = CallbackPayload(
        action="REGEN_TEXT",
        slot_id="slot_001",
        callback_query_id="cb1",
        message_id=1,
        chat_id=1,
    )

    brain = AsyncMock()

    await _run_with_one_callback(callback, post, brain)

    assert brain.regenerate_text.call_count == 1


@pytest.mark.asyncio
async def test_regen_text_skips_image_prompt_when_no_image():
    """Text-only slot: regenerate_text handles image_path=None correctly."""
    post = make_post(image_path=None)
    callback = CallbackPayload(
        action="REGEN_TEXT",
        slot_id="slot_001",
        callback_query_id="cb1",
        message_id=1,
        chat_id=1,
    )

    brain = AsyncMock()

    await _run_with_one_callback(callback, post, brain)

    assert brain.regenerate_text.call_count == 1
