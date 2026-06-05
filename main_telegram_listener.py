"""main_telegram_listener.py — Listens for Telegram approval callbacks.

Can run on Termux (mobile) or PC.

Usage:
  python main_telegram_listener.py
  python main_telegram_listener.py --dry-run  # print callbacks, no DB writes
"""
from __future__ import annotations
import asyncio
import argparse
from loguru import logger
import sys

from core.container import AppContainer
from social.reply_context_builder import build_reply_context
from config.schemas import PostAction


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Telegram listener")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--profile", default=None)
    return p


async def run(dry_run: bool = False, profile_name: str | None = None) -> None:
    logger.remove()
    logger.add(sys.stdout, format="{time} | {level} | {message}", level="INFO")

    container = await AppContainer.for_telegram_listener(profile_name=profile_name)
    logger.info(f"Telegram listener started profile={container.profile_name} dry_run={dry_run}")

    profile = container.profile
    queue_svc = container.queue_service
    memory_svc = container.memory_service
    comment_svc = container.comment_service
    brain = container.brain
    image_svc = container.image_service
    notifier = container.notifier
    publishers = container.publishers
    publishers_by_platform = {p.platform: p for p in publishers}

    async for callback in notifier.listen_for_callbacks():
        action = callback.action
        slot_id = callback.slot_id
        logger.info(f"Callback received: action={action} slot_id={slot_id}")

        if dry_run:
            logger.info(f"[DRY RUN] Would process action={action} for {slot_id}")
            await notifier.answer_callback(callback.callback_query_id, text=f"[dry-run] {action}")
            continue

        try:
            if action == PostAction.APPROVE.value:
                await queue_svc.update_status(slot_id, "APPROVED")
                await notifier.answer_callback(callback.callback_query_id, text="Approved ✅")
                logger.info(f"[APPROVED] {slot_id}")

            elif action == PostAction.CANCEL.value:
                await queue_svc.update_status(slot_id, "CANCELLED")
                await notifier.answer_callback(callback.callback_query_id, text="Cancelled ❌")
                logger.info(f"[CANCELLED] {slot_id}")

            elif action == PostAction.NO_IMAGE.value:
                posts = await queue_svc.get_due_posts_by_slot(slot_id)
                if posts:
                    post = posts[0]
                    updated = post.model_copy(update={"image_path": None, "status": "APPROVED"})
                    await queue_svc.enqueue(updated)
                    await notifier.answer_callback(callback.callback_query_id, text="Approved without image 🚫🖼")
                    logger.info(f"[NO_IMAGE] {slot_id} approved, image cleared")
                else:
                    await notifier.answer_callback(callback.callback_query_id, text="Slot not found")

            elif action == PostAction.REGEN_TEXT.value:
                posts = await queue_svc.get_due_posts_by_slot(slot_id)
                if posts:
                    post = posts[0]
                    new_mastodon, new_bluesky, new_image_prompt = await brain.regenerate_text(
                        post, profile.mood_templates
                    )
                    updated = post.model_copy(update={
                        "refined_text": new_mastodon,
                        "image_prompt": new_image_prompt,
                        "mastodon_text": new_mastodon,
                        "bluesky_text": new_bluesky,
                    })
                    await queue_svc.enqueue(updated)
                    spanish_preview = await brain.translate_es(new_mastodon)
                    await notifier.answer_callback(callback.callback_query_id, text="Text regenerated ✏️")
                    await notifier.send_approval_request(updated, spanish_preview=spanish_preview)
                    logger.info(f"[REGEN_TEXT] {slot_id} regenerated")
                else:
                    await notifier.answer_callback(callback.callback_query_id, text="Slot not found")

            elif action == PostAction.REGEN_IMAGE.value:
                posts = await queue_svc.get_due_posts_by_slot(slot_id)
                if posts:
                    post = posts[0]
                    clean_prompt = await brain.generate_image_prompt(post.refined_text, mood=post.raw_story.category.lower())
                    new_image_path = await image_svc.generate(clean_prompt, profile, slot_id=slot_id)
                    updated = post.model_copy(update={"image_path": new_image_path, "image_prompt": clean_prompt})
                    await queue_svc.enqueue(updated)
                    spanish_preview = await brain.translate_es(updated.refined_text)
                    await notifier.answer_callback(callback.callback_query_id, text="Image regenerated 🖼")
                    await notifier.send_approval_request(updated, spanish_preview=spanish_preview)
                    logger.info(f"[REGEN_IMAGE] {slot_id} new image at {new_image_path}")
                else:
                    await notifier.answer_callback(callback.callback_query_id, text="Slot not found")

            elif action == PostAction.REPLY_APPROVE.value:
                # slot_id here is actually the reply_id (set by send_reply_approval_request)
                reply_id = slot_id
                reply = await comment_svc.get_reply(reply_id)
                if reply is None:
                    await notifier.answer_callback(callback.callback_query_id, text="Reply not found")
                else:
                    publisher = publishers_by_platform.get(reply.platform)
                    if publisher is None:
                        await notifier.answer_callback(callback.callback_query_id, text="No publisher available")
                    else:
                        try:
                            comment = await comment_svc.get_comment(reply.comment_id)
                            ctx = await build_reply_context(
                                publisher=publisher,
                                comment=comment,
                                post_slot_id=reply.post_slot_id,
                                memory_service=memory_svc,
                            )
                            result = await publisher.publish_reply(reply, ctx)
                            await comment_svc.update_reply_status(reply_id, "PUBLISHED")
                            await notifier.answer_callback(callback.callback_query_id, text="Reply published ✅")
                            logger.info(f"[REPLY_PUBLISHED] {reply_id} → {result.url}")
                        except Exception as exc:
                            await comment_svc.update_reply_status(reply_id, "FAILED")
                            logger.error(f"[REPLY_FAILED] {reply_id}: {exc}")
                            await notifier.answer_callback(callback.callback_query_id, text="Publish failed — check logs")

            elif action == PostAction.REPLY_CANCEL.value:
                reply_id = slot_id
                await comment_svc.update_reply_status(reply_id, "CANCELLED")
                await notifier.answer_callback(callback.callback_query_id, text="Reply cancelled ❌")
                logger.info(f"[REPLY_CANCELLED] {reply_id}")

            else:
                await notifier.answer_callback(callback.callback_query_id, text="Unknown action")
                logger.warning(f"Unknown callback action: {action}")

        except Exception as exc:
            logger.error(f"Error handling {action} for {slot_id}: {exc}")
            await notifier.answer_callback(callback.callback_query_id, text="Error — check logs")


def main() -> None:
    args = build_arg_parser().parse_args()
    asyncio.run(run(dry_run=args.dry_run, profile_name=args.profile))


if __name__ == "__main__":
    main()
