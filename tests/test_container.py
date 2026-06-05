"""Tests for core/container.py — Composition root."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class MockDBService:
    """A mock that provides an async init_db method."""

    def __init__(self):
        self.init_db = AsyncMock()


@pytest.mark.asyncio
async def test_for_batch_constructs_all_deps():
    """for_batch should construct Brain, ImageService, adapters, and optional QueueService/Notifier."""
    from core.container import AppContainer

    profile = MagicMock()
    profile.daily_slots = 8
    profile.social = None

    mock_mem = MockDBService()
    mock_queue = MockDBService()

    with (
        patch("core.container.load_profile", return_value=profile),
        patch("core.container.MemoryService", return_value=mock_mem) as MockMem,
        patch("core.container.Brain") as MockBrain,
        patch("core.container.ImageService") as MockImg,
        patch("core.container.QueueService", return_value=mock_queue) as MockQueue,
        patch("core.container.TelegramNotifier"),
    ):
        container = await AppContainer.for_batch(profile_name="test_profile", dry_run=False)

    assert container.profile_name == "test_profile"
    assert container.brain is not None
    assert container.image_service is not None
    assert len(container.adapters) == 4
    # QueueService and notifier are constructed (not dry_run mode)
    MockQueue.assert_called()


@pytest.mark.asyncio
async def test_for_dispatcher_constructs_publishers():
    """for_dispatcher should construct MastodonPublisher + BlueskyPublisher when credentials exist."""
    from core.container import AppContainer

    profile = MagicMock()
    profile.daily_slots = 8
    social = MagicMock()
    social.mastodon_instance_url = "https://mastodon.social"
    social.bluesky_handle = "test.bsky.social"
    profile.social = social

    mock_mem = MockDBService()
    mock_queue = MockDBService()

    with (
        patch("core.container.load_profile", return_value=profile),
        patch("core.container.MemoryService", return_value=mock_mem) as MockMem,
        patch("core.container.MastodonPublisher") as MockMastoPub,
        patch("core.container.BlueskyPublisher") as MockBlueskyPub,
        patch("core.container.QueueService", return_value=mock_queue) as MockQueue,
        patch("os.getenv", return_value="fake_token"),
    ):
        container = await AppContainer.for_dispatcher(profile_name="test_profile", dry_run=False)

    assert container.profile_name == "test_profile"
    # MastodonPublisher should be constructed (credentials provided)
    assert len(container.publishers) >= 1


@pytest.mark.asyncio
async def test_for_reply_listener_constructs_deps():
    """for_reply_listener should construct Brain, CommentService, and comment fetchers."""
    from core.container import AppContainer

    profile = MagicMock()
    profile.daily_slots = 8
    social = MagicMock()
    social.mastodon_instance_url = "https://mastodon.social"
    social.bluesky_handle = ""
    profile.social = social

    mock_mem = MockDBService()
    mock_comment = MockDBService()

    with (
        patch("core.container.load_profile", return_value=profile),
        patch("core.container.MemoryService", return_value=mock_mem) as MockMem,
        patch("core.container.CommentService", return_value=mock_comment) as MockCommentSvc,
        patch("core.container.Brain") as MockBrain,
        patch("core.container.TelegramNotifier"),
        patch("core.container.MastodonCommentFetcher") as MockMastoFetch,
        patch("core.container.BlueskyCommentFetcher") as MockBlueskyFetch,
        patch("os.getenv", return_value="fake_token"),
    ):
        container = await AppContainer.for_reply_listener(profile_name="test_profile")

    assert container.profile_name == "test_profile"
    assert container.brain is not None
    assert container.comment_service is not None
    # Mastodon fetcher constructed (credentials provided)
    MockMastoFetch.assert_called()


@pytest.mark.asyncio
async def test_for_batch_dry_run_skips_queue_and_notifier():
    """for_batch with dry_run=True should skip QueueService and TelegramNotifier."""
    from core.container import AppContainer

    profile = MagicMock()
    profile.daily_slots = 8
    profile.social = None

    mock_mem = MockDBService()

    with (
        patch("core.container.load_profile", return_value=profile),
        patch("core.container.MemoryService", return_value=mock_mem) as MockMem,
        patch("core.container.Brain"),
        patch("core.container.ImageService"),
        patch("core.container.QueueService") as MockQueue,
        patch("core.container.TelegramNotifier") as MockNotif,
    ):
        container = await AppContainer.for_batch(profile_name="test_profile", dry_run=True)

    assert container.queue_service is None
    assert container.notifier is None


@pytest.mark.asyncio
async def test_for_dispatcher_dry_run_still_builds_queue():
    """for_dispatcher always constructs QueueService — main_dispatcher.py polls due posts
    and updates their status in dry_run mode too."""
    from core.container import AppContainer

    profile = MagicMock()
    profile.daily_slots = 8
    social = MagicMock()
    social.mastodon_instance_url = "https://mastodon.social"
    social.bluesky_handle = ""
    profile.social = social

    mock_mem = MockDBService()
    mock_queue = MockDBService()

    with (
        patch("core.container.load_profile", return_value=profile),
        patch("core.container.MemoryService", return_value=mock_mem) as MockMem,
        patch("core.container.MastodonPublisher") as MockMastoPub,
        patch("core.container.BlueskyPublisher"),
        patch("core.container.QueueService", return_value=mock_queue) as MockQueue,
        patch("os.getenv", return_value="fake_token"),
    ):
        container = await AppContainer.for_dispatcher(profile_name="test_profile", dry_run=True)

    assert container.queue_service is mock_queue
    assert len(container.publishers) >= 1
