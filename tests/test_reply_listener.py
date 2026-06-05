"""Tests for main_reply_listener.run() orchestration.

All external services (LMStudio, Telegram, DB, fetchers) are mocked.  The
loop is stopped after exactly one iteration by making asyncio.sleep raise
CancelledError.
"""
import pytest
import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from config.schemas import Comment


PROFILE_NAME = "alexa"


# ── helpers ────────────────────────────────────────────────────────────────────

def make_post_row(slot_id: str = "slot_001", mastodon_post_id: str = "masto_123") -> dict:
    return {
        "slot_id": slot_id,
        "refined_text": "Rust lifetimes are correct by construction.",
        "mastodon_post_id": mastodon_post_id,
        "bluesky_post_uri": None,
    }


def make_comment(comment_id: str = "mastodon:aaa") -> Comment:
    return Comment(
        comment_id=comment_id,
        platform="mastodon",
        post_slot_id="slot_001",
        author_handle="alice@fosstodon.org",
        content="What about lifetimes?",
        fetched_at=datetime(2026, 4, 15, 10, 0, tzinfo=timezone.utc),
        in_reply_to_id="masto_123",
    )


def _make_services(
    published_posts=None,
    due_slots=None,
    is_known: bool = False,
    relevant: bool = True,
    fetcher_comments=None,
    fetcher_raises: bool = False,
):
    """Return (memory_svc, comment_svc, brain, notifier, mastodon_fetcher) mocks."""
    if published_posts is None:
        published_posts = [make_post_row()]
    if due_slots is None:
        due_slots = ["slot_001"]
    if fetcher_comments is None:
        fetcher_comments = [make_comment()]

    memory_svc = AsyncMock()
    memory_svc.get_published_posts = AsyncMock(return_value=published_posts)

    comment_svc = AsyncMock()
    comment_svc.get_slots_due_for_check = AsyncMock(return_value=due_slots)
    comment_svc.is_comment_known = AsyncMock(return_value=is_known)

    brain = AsyncMock()
    brain.evaluate_relevance = AsyncMock(return_value=relevant)
    brain.generate_reply = AsyncMock(return_value="Lifetimes matter. Deal with it.")

    notifier = AsyncMock()

    mastodon_fetcher = AsyncMock()
    if fetcher_raises:
        mastodon_fetcher.fetch_replies = AsyncMock(side_effect=RuntimeError("network failure"))
    else:
        mastodon_fetcher.fetch_replies = AsyncMock(return_value=fetcher_comments)

    return memory_svc, comment_svc, brain, notifier, mastodon_fetcher


async def _run_once(
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher,
    dry_run=False, once=False, inject_comment=None, inject_platform="mastodon",
):
    """Run main_reply_listener.run() for one loop iteration, then stop."""
    from main_reply_listener import run

    # Build a mock container with the desired services
    container = MagicMock()
    container.memory_service = memory_svc
    container.comment_service = comment_svc
    container.brain = brain
    container.notifier = notifier
    container.mastodon_fetcher = mastodon_fetcher
    container.bluesky_fetcher = AsyncMock()

    with patch("core.container.AppContainer.for_reply_listener", return_value=container), \
         patch("asyncio.sleep", AsyncMock(side_effect=asyncio.CancelledError)):
        try:
            await run(
                dry_run=dry_run,
                profile_name=PROFILE_NAME,
                once=once,
                inject_comment=inject_comment,
                inject_platform=inject_platform,
            )
        except asyncio.CancelledError:
            pass


# ── tests ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_known_comment_is_skipped():
    """A comment already in the DB must not be re-evaluated or re-saved."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services(is_known=True)

    await _run_once(memory_svc, comment_svc, brain, notifier, mastodon_fetcher)

    brain.evaluate_relevance.assert_not_called()
    brain.generate_reply.assert_not_called()
    comment_svc.save_pending_reply.assert_not_called()
    notifier.send_reply_approval_request.assert_not_called()


@pytest.mark.asyncio
async def test_irrelevant_comment_not_replied_to():
    """Comment judged irrelevant: saved to DB (so we don't re-evaluate it) but no reply generated or sent."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services(
        is_known=False, relevant=False
    )

    await _run_once(memory_svc, comment_svc, brain, notifier, mastodon_fetcher)

    comment_svc.save_comment.assert_called_once()  # always saved so it won't be re-fetched
    brain.evaluate_relevance.assert_called_once()
    brain.generate_reply.assert_not_called()
    comment_svc.save_pending_reply.assert_not_called()
    notifier.send_reply_approval_request.assert_not_called()


@pytest.mark.asyncio
async def test_relevant_comment_full_pipeline():
    """Relevant comment triggers save_comment → generate_reply → save_pending_reply → send."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services(
        is_known=False, relevant=True
    )

    await _run_once(memory_svc, comment_svc, brain, notifier, mastodon_fetcher)

    comment_svc.save_comment.assert_called_once()
    brain.evaluate_relevance.assert_called_once()
    brain.generate_reply.assert_called_once()
    comment_svc.save_pending_reply.assert_called_once()
    notifier.send_reply_approval_request.assert_called_once()

    # The saved reply should reference the right comment and post
    saved_reply = comment_svc.save_pending_reply.call_args[0][0]
    assert saved_reply.comment_id == "mastodon:aaa"
    assert saved_reply.post_slot_id == "slot_001"
    assert saved_reply.platform == "mastodon"


@pytest.mark.asyncio
async def test_dry_run_skips_all_db_writes_and_send():
    """In dry-run mode, no DB writes and no Telegram messages — brain still runs."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services(
        is_known=False, relevant=True
    )

    await _run_once(memory_svc, comment_svc, brain, notifier, mastodon_fetcher, dry_run=True)

    # Brain still evaluates and generates
    brain.evaluate_relevance.assert_called_once()
    brain.generate_reply.assert_called_once()

    # Nothing written to DB, nothing sent
    comment_svc.save_comment.assert_not_called()
    comment_svc.save_pending_reply.assert_not_called()
    comment_svc.set_next_check_at.assert_not_called()
    notifier.send_reply_approval_request.assert_not_called()


@pytest.mark.asyncio
async def test_once_flag_exits_without_sleep():
    """--once exits after one pass without calling asyncio.sleep."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services(is_known=True)

    container = MagicMock()
    container.memory_service = AsyncMock(return_value=[])
    container.comment_service = comment_svc
    container.brain = brain
    container.notifier = notifier
    container.mastodon_fetcher = mastodon_fetcher
    container.bluesky_fetcher = AsyncMock()

    with patch("core.container.AppContainer.for_reply_listener", return_value=container):
        sleep_mock = AsyncMock()
        with patch("asyncio.sleep", sleep_mock):
            from main_reply_listener import run
            await run(dry_run=True, profile_name=PROFILE_NAME, once=True)

    sleep_mock.assert_not_called()


@pytest.mark.asyncio
async def test_inject_comment_dry_run_no_telegram():
    """--inject-comment --dry-run: brain runs but no DB writes and no Telegram."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services()

    container = MagicMock()
    container.memory_service = memory_svc
    container.comment_service = comment_svc
    container.brain = brain
    container.notifier = notifier
    container.mastodon_fetcher = mastodon_fetcher
    container.bluesky_fetcher = AsyncMock()

    with patch("core.container.AppContainer.for_reply_listener", return_value=container):
        from main_reply_listener import run
        await run(
            dry_run=True,
            profile_name=PROFILE_NAME,
            inject_comment="Cool post, how did you handle the lifetimes?",
            inject_platform="mastodon",
        )

    brain.evaluate_relevance.assert_called_once()
    brain.generate_reply.assert_called_once()
    comment_svc.save_comment.assert_not_called()
    comment_svc.save_pending_reply.assert_not_called()
    notifier.send_reply_approval_request.assert_not_called()


@pytest.mark.asyncio
async def test_inject_comment_sends_telegram_when_not_dry_run():
    """--inject-comment without --dry-run: saves reply and sends Telegram approval."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services()

    container = MagicMock()
    container.memory_service = memory_svc
    container.comment_service = comment_svc
    container.brain = brain
    container.notifier = notifier
    container.mastodon_fetcher = mastodon_fetcher
    container.bluesky_fetcher = AsyncMock()

    with patch("core.container.AppContainer.for_reply_listener", return_value=container):
        from main_reply_listener import run
        await run(
            dry_run=False,
            profile_name=PROFILE_NAME,
            inject_comment="Cool post, how did you handle the lifetimes?",
            inject_platform="mastodon",
        )

    brain.evaluate_relevance.assert_called_once()
    brain.generate_reply.assert_called_once()
    comment_svc.save_pending_reply.assert_called_once()
    notifier.send_reply_approval_request.assert_called_once()


@pytest.mark.asyncio
async def test_inject_comment_no_published_posts():
    """--inject-comment with no published posts logs an error and returns early."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services(
        published_posts=[]
    )

    container = MagicMock()
    container.memory_service = memory_svc
    container.comment_service = comment_svc
    container.brain = brain
    container.notifier = notifier
    container.mastodon_fetcher = mastodon_fetcher
    container.bluesky_fetcher = AsyncMock()

    with patch("core.container.AppContainer.for_reply_listener", return_value=container):
        from main_reply_listener import run
        await run(
            dry_run=True,
            profile_name=PROFILE_NAME,
            inject_comment="hello",
        )

    brain.evaluate_relevance.assert_not_called()


@pytest.mark.asyncio
async def test_fetcher_error_does_not_crash():
    """A fetcher exception is caught; set_next_check_at is still called for the slot."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services(
        fetcher_raises=True
    )

    # Should not raise
    await _run_once(memory_svc, comment_svc, brain, notifier, mastodon_fetcher)

    # Slot check is rescheduled even after a fetch error
    comment_svc.set_next_check_at.assert_called_once()
    slot_id_arg = comment_svc.set_next_check_at.call_args[0][0]
    assert slot_id_arg == "slot_001"


@pytest.mark.asyncio
async def test_set_next_check_at_called_per_due_slot():
    """set_next_check_at is called once for each slot that was due."""
    published = [make_post_row("slot_A", "masto_A"), make_post_row("slot_B", "masto_B")]
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services(
        published_posts=published,
        due_slots=["slot_A", "slot_B"],
        is_known=True,  # skip comment processing; focus on scheduling
    )

    await _run_once(memory_svc, comment_svc, brain, notifier, mastodon_fetcher)

    assert comment_svc.set_next_check_at.call_count == 2
    scheduled_slots = {call[0][0] for call in comment_svc.set_next_check_at.call_args_list}
    assert scheduled_slots == {"slot_A", "slot_B"}


@pytest.mark.asyncio
async def test_slot_missing_from_published_is_skipped():
    """A due slot not present in published posts is skipped without crashing."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services(
        published_posts=[],   # no published posts
        due_slots=["slot_ghost"],
    )

    await _run_once(memory_svc, comment_svc, brain, notifier, mastodon_fetcher)

    brain.evaluate_relevance.assert_not_called()
    comment_svc.save_pending_reply.assert_not_called()


@pytest.mark.asyncio
async def test_orphan_due_slot_is_deferred_to_avoid_log_spam():
    """A due slot whose post aged out of the reply window must have its next_check_at
    pushed forward, so we don't re-warn on every loop iteration."""
    memory_svc, comment_svc, brain, notifier, mastodon_fetcher = _make_services(
        published_posts=[],   # post no longer in window
        due_slots=["slot_orphan"],
    )

    await _run_once(memory_svc, comment_svc, brain, notifier, mastodon_fetcher)

    # set_next_check_at must be called once for the orphan slot
    assert comment_svc.set_next_check_at.call_count == 1
    args = comment_svc.set_next_check_at.call_args
    assert args[0][0] == "slot_orphan"
