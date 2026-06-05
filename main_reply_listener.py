"""main_reply_listener.py — Polls published posts for new comments and drafts replies.

Polling happens at random intervals per post (30 min – 2 hours) to simulate
natural behaviour. Approved replies are handled by main_telegram_listener.py.

Usage:
  python main_reply_listener.py
  python main_reply_listener.py --dry-run                         # log actions, no DB writes, no Telegram
  python main_reply_listener.py --dry-run --once                  # single pass then exit
  python main_reply_listener.py --dry-run --once --inject-comment "Great post, how did you approach X?"
  python main_reply_listener.py --profile alexa
"""
from __future__ import annotations
import asyncio
import argparse
import random
import uuid
from datetime import datetime, timezone, timedelta
from loguru import logger
import sys

from core.container import AppContainer
from config.schemas import Comment as _CommentSchema, PendingReply

MIN_POLL_INTERVAL = 1800   # 30 minutes
MAX_POLL_INTERVAL = 7200   # 2 hours
LOOP_SLEEP_MIN = 30
LOOP_SLEEP_MAX = 120
REPLY_WINDOW_DAYS = 14   # posts older than this are unlikely to get new replies


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="reply listener")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--profile", default=None)
    p.add_argument("--once", action="store_true",
                   help="Run one pass then exit (pairs well with --dry-run)")
    p.add_argument("--inject-comment", metavar="TEXT",
                   help="Synthesize a fake comment to test the reply pipeline end-to-end")
    p.add_argument("--inject-platform", default="mastodon", choices=["mastodon", "bluesky"],
                   help="Platform for the injected comment (default: mastodon)")
    return p


async def run(
    dry_run: bool = False,
    profile_name: str | None = None,
    once: bool = False,
    inject_comment: str | None = None,
    inject_platform: str = "mastodon",
) -> None:
    logger.remove()
    logger.add(sys.stdout, format="{time} | {level} | {message}", level="INFO")

    container = await AppContainer.for_reply_listener(profile_name=profile_name)
    logger.info(f"Reply listener started profile={container.profile_name} dry_run={dry_run}")

    memory_svc = container.memory_service
    comment_svc = container.comment_service
    brain = container.brain
    notifier = container.notifier
    mastodon_fetcher = container.mastodon_fetcher
    bluesky_fetcher = container.bluesky_fetcher

    # Register published posts into poll_state if not already present
    now = datetime.now(timezone.utc)
    published = await memory_svc.get_published_posts(since=now - timedelta(days=REPLY_WINDOW_DAYS))
    for post_row in published:
        slot_id = post_row["slot_id"]
        # Schedule first check at a random time in the next MIN–MAX window
        first_check = now + timedelta(seconds=random.randint(MIN_POLL_INTERVAL, MAX_POLL_INTERVAL))
        await comment_svc.register_slot(slot_id, first_check)

    logger.info(f"Registered {len(published)} published posts for comment polling")

    # --inject-comment: synthesize a fake comment against the most recent published post
    # and run the full evaluate → generate pipeline, then exit. No DB writes, no Telegram.
    if inject_comment:
        published = await memory_svc.get_published_posts()
        if not published:
            logger.error("[INJECT] No published posts found — run the batch and publish at least one post first")
            return
        target = published[-1]
        if inject_platform == "bluesky":
            in_reply_to_id = target.get("bluesky_post_uri") or target.get("mastodon_post_id") or "fake-id"
        else:
            in_reply_to_id = target.get("mastodon_post_id") or target.get("bluesky_post_uri") or "fake-id"
        _Comment = _CommentSchema
        fake_comment = _Comment(
            comment_id=f"injected-{uuid.uuid4()}",
            platform=inject_platform,
            post_slot_id=target["slot_id"],
            author_handle="@test_user",
            content=inject_comment,
            fetched_at=datetime.now(timezone.utc),
            in_reply_to_id=in_reply_to_id,
        )
        post_text = target["refined_text"]
        logger.info(f"[INJECT] Slot: {target['slot_id']}")
        logger.info(f"[INJECT] Post text: {post_text[:120]}...")
        logger.info(f"[INJECT] Comment ({inject_platform}): {inject_comment!r}")

        relevant = await brain.evaluate_relevance(fake_comment.content, post_text)
        logger.info(f"[INJECT] Relevance: {'YES' if relevant else 'NO'}")
        if relevant:
            reply_text = await brain.generate_reply(fake_comment.content, post_text, inject_platform)
            logger.info(f"[INJECT] Generated reply:\n{reply_text}")
            if dry_run:
                logger.info("[INJECT] Dry-run: skipping Telegram notification and DB writes")
            else:
                spanish_preview = await brain.translate_es(reply_text)
                reply = PendingReply(
                    reply_id=str(uuid.uuid4()),
                    comment_id=fake_comment.comment_id,
                    post_slot_id=target["slot_id"],
                    platform=inject_platform,
                    reply_text=reply_text,
                    created_at=datetime.now(timezone.utc),
                )
                await comment_svc.save_pending_reply(reply)
                await notifier.send_reply_approval_request(reply, fake_comment, post_text, spanish_preview=spanish_preview)
                logger.info("[INJECT] Telegram approval request sent")
        return

    while True:
        now = datetime.now(timezone.utc)

        # Also register any newly published posts that appeared since startup
        published = await memory_svc.get_published_posts(since=now - timedelta(days=REPLY_WINDOW_DAYS))
        for post_row in published:
            first_check = now + timedelta(seconds=random.randint(MIN_POLL_INTERVAL, MAX_POLL_INTERVAL))
            if not dry_run:
                await comment_svc.register_slot(post_row["slot_id"], first_check)

        due_slots = await comment_svc.get_slots_due_for_check(now)

        for slot_id in due_slots:
            post_row = next((p for p in published if p["slot_id"] == slot_id), None)
            if post_row is None:
                # Aged out of the REPLY_WINDOW_DAYS filter — bump check far into the future
                # so we stop re-warning every loop iteration.
                if not dry_run:
                    await comment_svc.set_next_check_at(
                        slot_id, now + timedelta(days=REPLY_WINDOW_DAYS)
                    )
                logger.info(f"Slot {slot_id} aged out of reply window — deferring next check")
                continue

            post_text = post_row["refined_text"]
            logger.info(f"Checking comments for slot {slot_id}")

            comments_found: list = []

            # Fetch from Mastodon
            mastodon_id = post_row.get("mastodon_post_id")
            if mastodon_fetcher and mastodon_id:
                try:
                    mc = await mastodon_fetcher.fetch_replies(mastodon_id, slot_id)
                    comments_found.extend(mc)
                    logger.info(f"  Mastodon: {len(mc)} replies fetched for {slot_id}")
                except Exception as exc:
                    logger.error(f"  Mastodon fetch failed for {slot_id}: {exc}")

            # Fetch from Bluesky
            bluesky_uri = post_row.get("bluesky_post_uri")
            if bluesky_fetcher and bluesky_uri:
                try:
                    bc = await bluesky_fetcher.fetch_replies(bluesky_uri, slot_id)
                    comments_found.extend(bc)
                    logger.info(f"  Bluesky: {len(bc)} replies fetched for {slot_id}")
                except Exception as exc:
                    logger.error(f"  Bluesky fetch failed for {slot_id}: {exc}")

            for comment in comments_found:
                if await comment_svc.is_comment_known(comment.comment_id):
                    continue  # already processed

                # Mark seen so we don't re-evaluate on the next poll cycle.
                # Skipped in dry-run so the test comment can be re-used across runs.
                if not dry_run:
                    await comment_svc.save_comment(comment)

                relevant = await brain.evaluate_relevance(comment.content, post_text)
                if not relevant:
                    logger.info(f"  Comment {comment.comment_id} deemed irrelevant — skipping")
                    continue

                reply_text = await brain.generate_reply(comment.content, post_text, comment.platform)
                reply = PendingReply(
                    reply_id=str(uuid.uuid4()),
                    comment_id=comment.comment_id,
                    post_slot_id=slot_id,
                    platform=comment.platform,
                    reply_text=reply_text,
                    created_at=datetime.now(timezone.utc),
                )

                if dry_run:
                    logger.info(
                        f"[DRY RUN] Would send reply approval for {comment.comment_id}:\n{reply_text}"
                    )
                    continue

                await comment_svc.save_pending_reply(reply)
                try:
                    spanish_preview = await brain.translate_es(reply_text)
                    await notifier.send_reply_approval_request(reply, comment, post_text, spanish_preview=spanish_preview)
                    logger.info(f"  Sent reply approval request for {comment.comment_id}")
                except Exception as exc:
                    logger.error(f"  Failed to send Telegram approval for {comment.comment_id}: {exc}")

            # Schedule next check at a random interval
            if not dry_run:
                next_check = now + timedelta(seconds=random.randint(MIN_POLL_INTERVAL, MAX_POLL_INTERVAL))
                await comment_svc.set_next_check_at(slot_id, next_check)
                logger.info(f"  Next check for {slot_id} at {next_check.isoformat()}")

        if once:
            break

        await asyncio.sleep(random.randint(LOOP_SLEEP_MIN, LOOP_SLEEP_MAX))


def main() -> None:
    args = build_arg_parser().parse_args()
    asyncio.run(run(
        dry_run=args.dry_run,
        profile_name=args.profile,
        once=args.once,
        inject_comment=args.inject_comment,
        inject_platform=args.inject_platform,
    ))


if __name__ == "__main__":
    main()
