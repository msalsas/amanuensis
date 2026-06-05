from __future__ import annotations
import asyncio
import httpx
from loguru import logger
from config.schemas import Post, ProfileConfig, PublishResult, PendingReply, ReplyContext
from services.memory_service import MemoryService
from social.base_publisher import Publisher

MAX_RETRIES = 3


class MastodonPublisher(Publisher):
    """Publishes posts to a Mastodon instance via its v1/v2 REST API."""
    platform = "mastodon"

    def __init__(
        self,
        instance_url: str,
        access_token: str,
        memory_service: MemoryService,
        profile: ProfileConfig,
    ):
        self.instance_url = instance_url.rstrip("/")
        self.access_token = access_token
        self.memory_service = memory_service
        self.profile = profile

    async def publish(self, post: Post) -> PublishResult:
        text = post.mastodon_text or post.refined_text
        headers = {"Authorization": f"Bearer {self.access_token}"}

        for attempt in range(MAX_RETRIES):
            if await self.memory_service.is_published(post.slot_id):
                raise RuntimeError(f"Slot {post.slot_id} already published — aborting retry")
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    media_id = None
                    if post.image_path is not None:
                        try:
                            with open(post.image_path, "rb") as f:
                                media_resp = await client.post(
                                    f"{self.instance_url}/api/v2/media",
                                    headers=headers,
                                    files={"file": f},
                                )
                            media_resp.raise_for_status()
                            media_id = media_resp.json()["id"]
                            if media_resp.status_code == 202:
                                for _ in range(10):
                                    await asyncio.sleep(1)
                                    poll = await client.get(
                                        f"{self.instance_url}/api/v1/media/{media_id}",
                                        headers=headers,
                                    )
                                    if poll.status_code == 200:
                                        break
                        except FileNotFoundError:
                            logger.warning("Image file not found: {} — publishing text-only", post.image_path)

                    payload: dict = {"status": text, "language": "en", "visibility": "public"}
                    if media_id:
                        payload["media_ids"] = [media_id]
                    status_resp = await client.post(
                        f"{self.instance_url}/api/v1/statuses",
                        headers=headers,
                        json=payload,
                    )
                    status_resp.raise_for_status()
                    data = status_resp.json()
                    status_id = data["id"]
                    handle = self.profile.handle.lstrip("@")
                    url = f"{self.instance_url}/@{handle}/{status_id}"
                    return PublishResult(platform="mastodon", platform_id=status_id, url=url)

            except httpx.HTTPError:
                if attempt == MAX_RETRIES - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

        raise RuntimeError("Exhausted retries")

    async def publish_reply(self, reply: PendingReply, ctx: ReplyContext) -> PublishResult:
        """Post a reply to an existing status. Mastodon only needs the parent ID."""
        headers = {"Authorization": f"Bearer {self.access_token}"}
        for attempt in range(MAX_RETRIES):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        f"{self.instance_url}/api/v1/statuses",
                        headers=headers,
                        json={"status": reply.reply_text, "in_reply_to_id": ctx.parent_uri},
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    status_id = data["id"]
                    handle = self.profile.handle.lstrip("@")
                    url = f"{self.instance_url}/@{handle}/{status_id}"
                    return PublishResult(platform="mastodon", platform_id=status_id, url=url)
            except httpx.HTTPError:
                if attempt == MAX_RETRIES - 1:
                    raise
                await asyncio.sleep(2 ** attempt)
        raise RuntimeError("Exhausted retries")
