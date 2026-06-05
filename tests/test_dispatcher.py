"""Dispatcher-level integration tests for publish flow."""
import asyncio
import pytest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch, MagicMock

from config.schemas import Post, RawStory, PublishResult


def make_post(slot_id: str = "slot_001") -> Post:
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
        refined_text="Some text.",
        scheduled_at=datetime(2026, 4, 17, 9, 0, tzinfo=timezone.utc),
        status="APPROVED",
    )


@pytest.mark.asyncio
async def test_dispatcher_forwards_bluesky_cid_to_record_publish():
    """Dispatcher must pass PublishResult objects to record_publish."""
    from main_dispatcher import run

    post = make_post("slot_cid_test")

    memory_svc = AsyncMock()
    queue_svc = AsyncMock()
    queue_svc.get_due_posts = AsyncMock(side_effect=[[post], asyncio.CancelledError()])
    queue_svc.update_status = AsyncMock()

    class FakeMastodon:
        def __init__(self, **kwargs):
            pass

        async def publish(self, post):
            return PublishResult(platform="mastodon", platform_id="mastodon_111", url="https://mastodon.social/@alexa/111")

    class FakeBluesky:
        def __init__(self, **kwargs):
            pass

        async def publish(self, post):
            return PublishResult(platform="bluesky", platform_id="at://did/post/abc", url="https://bsky.app/profile/alexa/post/abc", cid="bafycid_expected")

    container = MagicMock()
    container.memory_service = memory_svc
    container.queue_service = queue_svc
    container.publishers = [FakeMastodon(), FakeBluesky()]
    container.profile_name = "alexa"

    with patch("main_dispatcher.AppContainer.for_dispatcher", return_value=container), \
         patch("main_dispatcher.asyncio.sleep", side_effect=asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await run(dry_run=False, profile_name="alexa")

    memory_svc.record_publish.assert_called_once()
    slot_id, results = memory_svc.record_publish.call_args[0]
    bsky_result = next(r for r in results if r.platform == "bluesky")
    assert bsky_result.cid == "bafycid_expected"


@pytest.mark.asyncio
async def test_dispatcher_slot2_mastodon_id_is_none_when_mastodon_fails():
    """If Mastodon fails on slot 2, record_publish for slot 2 must only contain Bluesky result.

    This guards against stale platform IDs leaking from a prior slot's shared publisher instance.
    """
    from main_dispatcher import run

    slot1 = make_post("slot_001")
    slot2 = make_post("slot_002")

    memory_svc = AsyncMock()
    queue_svc = AsyncMock()
    queue_svc.update_status = AsyncMock()
    # Return slots one at a time so we can test each independently
    queue_svc.get_due_posts = AsyncMock(side_effect=[[slot1], [slot2], asyncio.CancelledError()])

    mastodon_call_count = 0

    class FakeMastodon:
        def __init__(self, **kwargs):
            pass

        async def publish(self, post):
            nonlocal mastodon_call_count
            mastodon_call_count += 1
            if mastodon_call_count == 1:
                return PublishResult(platform="mastodon", platform_id="mastodon_111", url="https://mastodon.social/@alexa/111")
            raise Exception("rate limit")

    class FakeBluesky:
        def __init__(self, **kwargs):
            pass

        async def publish(self, post):
            return PublishResult(platform="bluesky", platform_id="at://did/post/abc", url="https://bsky.app/profile/alexa/post/abc", cid="bafycid999")

    container = MagicMock()
    container.memory_service = memory_svc
    container.queue_service = queue_svc
    container.publishers = [FakeMastodon(), FakeBluesky()]
    container.profile_name = "alexa"

    with patch("main_dispatcher.AppContainer.for_dispatcher", return_value=container), \
         patch("main_dispatcher.asyncio.sleep", side_effect=[None, asyncio.CancelledError]):
        with pytest.raises(asyncio.CancelledError):
            await run(dry_run=False, profile_name="alexa")

    calls = memory_svc.record_publish.call_args_list
    # slot_001: both publishers succeeded → should have mastodon + bluesky results
    assert len(calls) >= 1
    args1, kwargs1 = calls[0]
    slot_id1, results1 = args1
    platforms1 = [r.platform for r in results1]
    assert "mastodon" in platforms1
    assert "bluesky" in platforms1

    # slot_002: Mastodon failed, Bluesky succeeded → only bluesky result
    slot2_call = next((c for c in calls if c.args and c.args[0] == "slot_002"), None)
    assert slot2_call is not None, "record_publish was not called for slot_002 (Bluesky succeeded)"
    args2, kwargs2 = slot2_call
    slot_id2, results2 = args2
    platforms2 = [r.platform for r in results2]
    assert "mastodon" not in platforms2, "Mastodon failed so its result should not be recorded"
    assert "bluesky" in platforms2
