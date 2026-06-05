"""main_batch.py — Daily batch runner.

Usage:
  python main_batch.py            # full run with live services
  python main_batch.py --dry-run  # print generated posts, no Telegram calls, no DB writes
"""
from __future__ import annotations
import asyncio
import argparse
from loguru import logger
import sys

from core.container import AppContainer
from core.factory import BatchFactory


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch generator")
    p.add_argument("--dry-run", action="store_true", help="Generate posts without writing to DB or Telegram")
    p.add_argument("--trace", action="store_true", help="Log full LM prompts and responses to stdout")
    p.add_argument("--profile", default=None, help="Override ACTIVE_PROFILE from .env")
    return p


async def run(dry_run: bool = False, trace: bool = False, profile_name: str | None = None) -> None:
    logger.remove()
    logger.add(sys.stdout, format="{time} | {level} | {message}", level="INFO")

    container = await AppContainer.for_batch(profile_name=profile_name, dry_run=dry_run, trace=trace)
    profile = container.profile

    logger.info(f"Starting batch for profile={container.profile_name} dry_run={dry_run} trace={trace}")

    try:
        factory = BatchFactory(
            profile=profile,
            adapters=container.adapters,
            brain=container.brain,
            image_service=container.image_service,
            memory_service=container.memory_service,
            story_enricher=container.story_enricher,
        )

        logger.info("Creating batch...")
        posts = await factory.create_batch()

        if len(posts) < profile.daily_slots:
            logger.warning(
                f"Only {len(posts)}/{profile.daily_slots} slots filled — adapters returned too few stories"
            )

        if dry_run:
            logger.info(f"[DRY RUN] {len(posts)} posts generated. Nothing written to DB or sent.")
            for i, post in enumerate(posts, 1):
                print(f"\n--- Post {i}/{len(posts)} [{post.slot_id}] ---")
                print(f"Category : {post.raw_story.category}")
                print(f"Source   : {post.raw_story.source}")
                print(f"Title    : {post.raw_story.title}")
                print(f"Post     : {post.refined_text}")
                print(f"Image    : {post.image_path}")
                print(f"Scheduled: {post.scheduled_at}")
            return

        for post in posts:
            logger.info(
                f"[SLOT {post.slot_id}] Source={post.raw_story.source} | "
                f"Raw=\"{post.raw_story.title}\" | "
                f"Refined=\"{post.refined_text[:60]}...\" | "
                f"ImgPrompt=\"{(post.image_prompt or '')[:40]}...\" | "
                f"ScheduledAt={post.scheduled_at}"
            )
            spanish_preview: str = ""
            try:
                spanish_preview = await container.brain.translate_es(post.refined_text)
            except Exception:
                logger.warning(f"[SLOT {post.slot_id}] translate_es failed — continuing without Spanish preview")
            await container.memory_service.save_post(post)
            metrics = factory.validation_metrics.get(post.slot_id)
            if metrics is not None:
                attempts, skipped = metrics
                await container.memory_service.record_validation(
                    post.slot_id, attempts=attempts, skipped=skipped
                )
            await container.queue_service.enqueue(post)
            await container.notifier.send_approval_request(post, spanish_preview=spanish_preview)
            logger.info(f"[SLOT {post.slot_id}] Saved, enqueued, and sent to Telegram")
    finally:
        if container.brain is not None:
            await container.brain.aclose()


def main() -> None:
    args = build_arg_parser().parse_args()
    asyncio.run(run(dry_run=args.dry_run, trace=args.trace, profile_name=args.profile))


if __name__ == "__main__":
    main()
