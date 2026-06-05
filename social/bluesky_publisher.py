from __future__ import annotations
import asyncio
import io
import mimetypes
import re
import httpx
from loguru import logger
from config.schemas import Post, PublishResult, PendingReply, ReplyContext
from config.retries import DEFAULT_RETRY_BACKOFF_SECONDS
from config.platform import get_limit, Platform
from services.memory_service import MemoryService
from social.base_publisher import Publisher

_MAX_IMAGE_BYTES = 950 * 1024
MAX_RETRIES = len(DEFAULT_RETRY_BACKOFF_SECONDS)

BSKY_BASE = "https://bsky.social/xrpc"


def _raise_with_body(resp: httpx.Response) -> None:
    if resp.is_error:
        logger.error("[BlueskyPublisher] HTTP {} {} — body: {}", resp.status_code, resp.url, resp.text)
    resp.raise_for_status()


def _build_facets(text: str) -> list[dict]:
    """Compute Bluesky richtext facets for hashtags and URLs.

    Bluesky uses UTF-8 byte offsets, not codepoint indices.
    """
    facets: list[dict] = []
    for m in _HASHTAG_RE.finditer(text):
        byte_start = len(text[: m.start()].encode("utf-8"))
        byte_end = len(text[: m.end()].encode("utf-8"))
        facets.append({
            "index": {"byteStart": byte_start, "byteEnd": byte_end},
            "features": [{"$type": "app.bsky.richtext.facet#tag", "tag": m.group(1)}],
        })
    for m in _URL_RE.finditer(text):
        url = m.group(0).rstrip(".,);:!?")
        byte_start = len(text[: m.start()].encode("utf-8"))
        byte_end = byte_start + len(url.encode("utf-8"))
        facets.append({
            "index": {"byteStart": byte_start, "byteEnd": byte_end},
            "features": [{"$type": "app.bsky.richtext.facet#link", "uri": url}],
        })
    return facets


_HASHTAG_RE = re.compile(r"#(\w+)")
_URL_RE = re.compile(r"https?://\S+")


class BlueskyPublisher(Publisher):
    """Publishes posts to Bluesky via the AT Protocol XRPC API."""
    platform = Platform.BLUESKY.value

    def __init__(
        self,
        handle: str,
        app_password: str,
        memory_service: MemoryService,
    ):
        self.handle = handle
        self.app_password = app_password
        self.memory_service = memory_service

    async def publish(self, post: Post) -> PublishResult:
        text = post.bluesky_text or post.refined_text

        grapheme_count = len(text)
        if grapheme_count > get_limit(Platform.BLUESKY):
            raise ValueError(f"bluesky_text is {grapheme_count} graphemes, exceeds Bluesky's {get_limit(Platform.BLUESKY)} limit")

        for attempt in range(MAX_RETRIES):
            if await self.memory_service.is_published(post.slot_id):
                raise RuntimeError(f"Slot {post.slot_id} already published — aborting retry")
            try:
                session = await self._create_session()
                jwt = session["accessJwt"]
                did = session["did"]

                blob = None
                if post.image_path is not None:
                    try:
                        blob = await self._upload_blob(post.image_path, jwt)
                    except FileNotFoundError:
                        logger.warning("Image file not found: {} — publishing text-only", post.image_path)
                result = await self._create_record(text, blob, did, jwt, image_prompt=post.image_prompt)
                return result

            except httpx.HTTPError as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    if exc.response.status_code == 400:
                        raise
                    if exc.response.status_code == 401 and attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                if attempt == MAX_RETRIES - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

        raise RuntimeError("Exhausted retries")

    async def _create_session(self) -> dict:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{BSKY_BASE}/com.atproto.server.createSession",
                json={"identifier": self.handle, "password": self.app_password},
            )
            _raise_with_body(resp)
        return resp.json()

    async def _upload_blob(self, image_path: str, jwt: str) -> dict:
        mime_type, _ = mimetypes.guess_type(image_path)
        mime_type = mime_type or "image/jpeg"
        try:
            with open(image_path, "rb") as f:
                image_bytes = f.read()
        except OSError as exc:
            logger.error(f"[BlueskyPublisher] failed to read image {image_path}: {exc}")
            raise
        if len(image_bytes) > _MAX_IMAGE_BYTES:
            from PIL import Image
            buf = io.BytesIO()
            Image.open(io.BytesIO(image_bytes)).save(buf, format="JPEG", quality=85, optimize=True)
            image_bytes = buf.getvalue()
            mime_type = "image/jpeg"
            if len(image_bytes) > _MAX_IMAGE_BYTES:
                raise ValueError(f"Image still exceeds 950 KB after reencoding ({len(image_bytes)} bytes)")
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{BSKY_BASE}/com.atproto.repo.uploadBlob",
                headers={
                    "Authorization": f"Bearer {jwt}",
                    "Content-Type": mime_type,
                },
                content=image_bytes,
            )
            _raise_with_body(resp)
        return resp.json()["blob"]

    async def _create_record(self, text: str, blob: dict | None, did: str, jwt: str, image_prompt: str | None = None) -> PublishResult:
        record: dict = {
            "$type": "app.bsky.feed.post",
            "text": text,
            "createdAt": self._utc_now(),
        }
        facets = _build_facets(text)
        if facets:
            record["facets"] = facets
        if blob is not None:
            record["embed"] = {
                "$type": "app.bsky.embed.images",
                "images": [{"image": blob, "alt": (image_prompt or "")[:1000]}],
            }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{BSKY_BASE}/com.atproto.repo.createRecord",
                headers={"Authorization": f"Bearer {jwt}"},
                json={"repo": did, "collection": "app.bsky.feed.post", "record": record},
            )
            _raise_with_body(resp)
        data = resp.json()
        rkey = data["uri"].split("/")[-1]
        url = f"https://bsky.app/profile/{self.handle}/post/{rkey}"
        return PublishResult(
            platform=Platform.BLUESKY.value,
            platform_id=data["uri"],
            url=url,
            cid=data["cid"],
        )

    async def fetch_record_cid(self, uri: str) -> str:
        """Fetch the CID for a post URI via getPostThread (depth=0)."""
        session = await self._create_session()
        jwt = session["accessJwt"]
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(
                f"{BSKY_BASE}/app.bsky.feed.getPostThread",
                headers={"Authorization": f"Bearer {jwt}"},
                params={"uri": uri, "depth": 0},
            )
            _raise_with_body(resp)
        try:
            data = resp.json()
            return data["thread"]["post"]["cid"]
        except (KeyError, IndexError) as exc:
            logger.error(
                f"[BlueskyPublisher] malformed getPostThread response for {uri}: {exc} — "
                f"body preview: {resp.text[:200]}"
            )
            raise RuntimeError(
                f"Malformed getPostThread response from Bluesky for URI {uri}: {exc}. "
                f"Response body (first 200 chars): {resp.text[:200]!r}"
            ) from exc

    async def publish_reply(self, reply: PendingReply, ctx: ReplyContext) -> PublishResult:
        """Post a threaded reply. Bluesky needs root and parent URIs/CIDs distinctly."""
        if not ctx.root_cid or not ctx.parent_cid:
            raise ValueError(
                f"Bluesky publish_reply requires root_cid and parent_cid, got "
                f"root_cid={ctx.root_cid!r} parent_cid={ctx.parent_cid!r}"
            )
        for attempt in range(MAX_RETRIES):
            try:
                session = await self._create_session()
                jwt = session["accessJwt"]
                did = session["did"]
                record = {
                    "$type": "app.bsky.feed.post",
                    "text": reply.reply_text,
                    "reply": {
                        "root": {"uri": ctx.root_uri, "cid": ctx.root_cid},
                        "parent": {"uri": ctx.parent_uri, "cid": ctx.parent_cid},
                    },
                    "createdAt": self._utc_now(),
                }
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(
                        f"{BSKY_BASE}/com.atproto.repo.createRecord",
                        headers={"Authorization": f"Bearer {jwt}"},
                        json={"repo": did, "collection": "app.bsky.feed.post", "record": record},
                    )
                    _raise_with_body(resp)
                data = resp.json()
                rkey = data["uri"].split("/")[-1]
                url = f"https://bsky.app/profile/{self.handle}/post/{rkey}"
                return PublishResult(platform=Platform.BLUESKY.value, platform_id=data["uri"], url=url, cid=data["cid"])
            except httpx.HTTPError:
                if attempt == MAX_RETRIES - 1:
                    raise
                await asyncio.sleep(2 ** attempt)
        raise RuntimeError("Exhausted retries")

    def _utc_now(self) -> str:
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
