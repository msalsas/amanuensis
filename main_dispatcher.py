"""main_dispatcher.py — Persistent loop that publishes approved posts.

Usage:
  python main_dispatcher.py
  python main_dispatcher.py --dry-run  # log what would be published, no API calls
"""
from __future__ import annotations
import asyncio
import argparse
from datetime import datetime, timezone
from loguru import logger
import sys

from core.container import AppContainer
from config.schemas import PublishResult


POLL_INTERVAL = 60  # seconds


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="dispatcher")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--profile", default=None)
    return p


async def run(dry_run: bool = False, profile_name: str | None = None) -> None:
    logger.remove()
    logger.add(sys.stdout, format="{time} | {level} | {message}", level="INFO")

    container = await AppContainer.for_dispatcher(profile_name=profile_name, dry_run=dry_run)

    logger.info(f"Dispatcher started profile={container.profile_name} dry_run={dry_run}")

    memory_svc = container.memory_service
    queue_svc = container.queue_service
    publishers = container.publishers

    while True:
        now = datetime.now(tz=timezone.utc)
        due_posts = await queue_svc.get_due_posts(now)

        for i, post in enumerate(due_posts):
            if dry_run:
                logger.info(f"[DRY RUN] Would publish {post.slot_id}: {post.refined_text[:60]}")
                await queue_svc.update_status(post.slot_id, "PUBLISHED")
                continue

            success_urls: list[str] = []
            publish_results: list[PublishResult] = []
            failed_names: list[str] = []
            for publisher in publishers:
                try:
                    result = await publisher.publish(post)
                    success_urls.append(result.url)
                    publish_results.append(result)
                    logger.info(f"[{publisher.__class__.__name__}] {post.slot_id} → {result.url}")
                except Exception as exc:
                    logger.exception(f"[{publisher.__class__.__name__}] FAILED {post.slot_id}: {exc}")
                    failed_names.append(publisher.__class__.__name__)

            if success_urls:
                await queue_svc.update_status(post.slot_id, "PUBLISHED")
                await memory_svc.record_publish(post.slot_id, publish_results)
                if failed_names:
                    published_platforms = [r.platform for r in publish_results]
                    logger.warning(f"[PARTIAL] {post.slot_id} published to {published_platforms} but FAILED on {failed_names} — urls={success_urls}")
                else:
                    logger.info(f"[PUBLISHED] {post.slot_id} urls={success_urls}")
            else:
                await queue_svc.update_status(post.slot_id, "FAILED")
                logger.error(f"[FAILED] {post.slot_id}: all publishers failed")

            if i < len(due_posts) - 1:
                await asyncio.sleep(10)

        await asyncio.sleep(POLL_INTERVAL)


def main() -> None:
    args = build_arg_parser().parse_args()
    asyncio.run(run(dry_run=args.dry_run, profile_name=args.profile))


if __name__ == "__main__":
    main()
