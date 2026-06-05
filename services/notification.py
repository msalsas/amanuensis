from __future__ import annotations
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Optional
import httpx
from loguru import logger
from config.schemas import Post, PendingReply, Comment, PostAction
from config.retries import TELEGRAM_RETRY_BACKOFF_SECONDS

TELEGRAM_API = "https://api.telegram.org/bot{token}/{method}"
RECONNECT_DELAY = 5  # seconds before retrying after a Telegram error


async def _send_with_retry(send_fn, label: str):
    """Run `send_fn` (a no-arg async callable) with retry on httpx.HTTPError."""
    attempts = len(TELEGRAM_RETRY_BACKOFF_SECONDS) + 1
    for attempt in range(attempts):
        try:
            return await send_fn()
        except httpx.HTTPError as exc:
            if attempt >= attempts - 1:
                logger.error(f"[Telegram {label}] failed after {attempts} attempts: {exc}")
                raise
            wait = TELEGRAM_RETRY_BACKOFF_SECONDS[attempt]
            logger.warning(
                f"[Telegram {label}] attempt {attempt + 1}/{attempts} failed ({exc}); "
                f"retrying in {wait}s"
            )
            await asyncio.sleep(wait)


@dataclass
class CallbackPayload:
    action: str
    slot_id: str
    callback_query_id: str
    message_id: int
    chat_id: int


class TelegramNotifier:
    def __init__(self, bot_token: str, chat_id: str):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self._last_update_id = 0

    def _url(self, method: str) -> str:
        return TELEGRAM_API.format(token=self.bot_token, method=method)

    @staticmethod
    def _escape_html(text: str) -> str:
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    @staticmethod
    def _safe_truncate(text: str, max_len: int) -> str:
        if len(text) <= max_len:
            return text
        truncated = text[:max_len]
        amp = truncated.rfind("&")
        if amp != -1 and ";" not in truncated[amp:]:
            truncated = truncated[:amp]
        return truncated

    def _build_caption(self, post: Post, spanish_preview: str | None = None, max_len: int = 1024) -> tuple[str, bool]:
        """Build the approval message showing both published versions verbatim.

        Returns (caption, truncated). `truncated` is True if either body was clipped.
        """
        e = self._escape_html
        mastodon_text = post.mastodon_text or post.refined_text
        bluesky_text = post.bluesky_text or post.refined_text
        header = f"<b>[{e(post.slot_id)}]</b> <code>{e(post.raw_story.category)}</code>\n\n"
        sections = (
            f"<b>🐘 Mastodon ({len(mastodon_text)})</b>\n{e(mastodon_text)}\n\n"
            f"<b>🦋 Bluesky ({len(bluesky_text)})</b>\n{e(bluesky_text)}"
        )
        spanish = f"\n\n<i>🇪🇸 {e(spanish_preview)}</i>" if spanish_preview else ""
        full = header + sections + spanish
        if len(full) <= max_len:
            return full, False
        # Drop Spanish first — it contains <i> tags that break Telegram HTML if truncated mid-tag.
        without_spanish = header + sections
        if len(without_spanish) <= max_len:
            return without_spanish, False
        # Still too long: truncate plain-escaped body only (no unclosed HTML tags remain).
        return self._safe_truncate(without_spanish, max_len), True

    async def send_approval_request(self, post: Post, spanish_preview: str | None = None) -> None:
        """Send post text + image (if available) + source link + inline keyboard."""
        has_image = bool(post.image_path and Path(post.image_path).exists())
        caption_max = 1024 if has_image else 4096
        caption, truncated = self._build_caption(post, spanish_preview=spanish_preview, max_len=caption_max)
        reply_markup = json.dumps({
            "inline_keyboard": [
                [
                    {"text": f"✅ {PostAction.APPROVE.value}",     "callback_data": f"{PostAction.APPROVE.value}:{post.slot_id}"},
                    {"text": f"🚫 {PostAction.NO_IMAGE.value}",    "callback_data": f"{PostAction.NO_IMAGE.value}:{post.slot_id}"},
                    {"text": f"❌ {PostAction.CANCEL.value}",       "callback_data": f"{PostAction.CANCEL.value}:{post.slot_id}"},
                ],
                [
                    {"text": f"✏️ {PostAction.REGEN_TEXT.value}",  "callback_data": f"{PostAction.REGEN_TEXT.value}:{post.slot_id}"},
                    {"text": f"🖼 {PostAction.REGEN_IMAGE.value}", "callback_data": f"{PostAction.REGEN_IMAGE.value}:{post.slot_id}"},
                ],
            ]
        })

        async def _send():
            async with httpx.AsyncClient() as client:
                if has_image:
                    try:
                        with open(post.image_path, "rb") as img_file:
                            resp = await client.post(
                                self._url("sendPhoto"),
                                data={
                                    "chat_id": self.chat_id,
                                    "caption": self._safe_truncate(caption, 1024),
                                    "parse_mode": "HTML",
                                    "reply_markup": reply_markup,
                                },
                                files={"photo": img_file},
                            )
                    except OSError as exc:
                        logger.error(f"[Telegram] failed to read image {post.image_path}: {exc}")
                        raise
                else:
                    resp = await client.post(
                        self._url("sendMessage"),
                        json={
                            "chat_id": self.chat_id,
                            "text": caption,
                            "parse_mode": "HTML",
                            "reply_markup": reply_markup,
                        },
                    )
                if not resp.is_success:
                    logger.error(f"Telegram error {resp.status_code}: {resp.text}")
                resp.raise_for_status()

        await _send_with_retry(_send, label=f"approval {post.slot_id}")

        if has_image and truncated:
            e = self._escape_html
            mastodon_text = post.mastodon_text or post.refined_text
            bluesky_text = post.bluesky_text or post.refined_text
            full_text = (
                f"<b>🐘 Mastodon ({len(mastodon_text)})</b>\n{e(mastodon_text)}\n\n"
                f"<b>🦋 Bluesky ({len(bluesky_text)})</b>\n{e(bluesky_text)}"
            )
            async def _send_full():
                async with httpx.AsyncClient() as client:
                    resp = await client.post(
                        self._url("sendMessage"),
                        json={
                            "chat_id": self.chat_id,
                            "text": self._safe_truncate(full_text, 4096),
                            "parse_mode": "HTML",
                        },
                    )
                    resp.raise_for_status()
            await _send_with_retry(_send_full, label=f"approval-full {post.slot_id}")

    async def send_reply_approval_request(
        self, reply: PendingReply, comment: Comment, post_text: str,
        spanish_preview: str | None = None,
    ) -> None:
        """Send a reply draft to Telegram for human approval. No image for replies."""
        e = self._escape_html
        caption = (
            f"<b>Reply request [{e(reply.platform)}]</b>\n\n"
            f"<b>Original post:</b>\n{e(post_text)}\n\n"
            f"<b>Comment by @{e(comment.author_handle)}:</b>\n{e(comment.content)}\n\n"
            f"<b>Proposed reply:</b>\n{e(reply.reply_text)}"
        )
        if spanish_preview:
            caption += f"\n\n<i>🇪🇸 {e(spanish_preview)}</i>"
        reply_markup = json.dumps({
            "inline_keyboard": [[
                {"text": f"✅ {PostAction.REPLY_APPROVE.value}", "callback_data": f"{PostAction.REPLY_APPROVE.value}:{reply.reply_id}"},
                {"text": f"❌ {PostAction.REPLY_CANCEL.value}",  "callback_data": f"{PostAction.REPLY_CANCEL.value}:{reply.reply_id}"},
            ]]
        })
        async def _send():
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self._url("sendMessage"),
                    json={
                        "chat_id": self.chat_id,
                        "text": self._safe_truncate(caption, 4096),
                        "parse_mode": "HTML",
                        "reply_markup": reply_markup,
                    },
                )
                resp.raise_for_status()

        await _send_with_retry(_send, label=f"reply approval {reply.reply_id}")

    async def answer_callback(self, callback_query_id: str, text: str = "") -> None:
        """Dismiss the loading spinner on the Telegram button (best-effort, never raises)."""
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self._url("answerCallbackQuery"),
                    json={"callback_query_id": callback_query_id, "text": text},
                )
                resp.raise_for_status()
        except httpx.HTTPError as exc:
            # Callback query IDs expire after ~30s; 400 here is permanent, not retryable.
            logger.warning(f"[answer_callback {callback_query_id}] ignored: {exc}")

    def _parse_callback(self, update: dict) -> Optional[CallbackPayload]:
        cb = update.get("callback_query")
        if not cb:
            return None
        data = cb.get("data", "")
        if ":" not in data:
            return None
        action, slot_id = data.split(":", 1)
        return CallbackPayload(
            action=action,
            slot_id=slot_id,
            callback_query_id=cb["id"],
            message_id=cb["message"]["message_id"],
            chat_id=cb["message"]["chat"]["id"],
        )

    async def listen_for_callbacks(self) -> AsyncIterator[CallbackPayload]:
        """Long-poll Telegram for callback updates. Reconnects on error."""
        while True:
            try:
                async with httpx.AsyncClient(timeout=35.0) as client:
                    resp = await client.get(
                        self._url("getUpdates"),
                        params={"offset": self._last_update_id + 1, "timeout": 30},
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    for update in data.get("result", []):
                        self._last_update_id = update["update_id"]
                        payload = self._parse_callback(update)
                        if payload:
                            yield payload
            except Exception as exc:
                logger.warning(f"Telegram polling error: {exc} — retrying in {RECONNECT_DELAY}s")
                await asyncio.sleep(RECONNECT_DELAY)
