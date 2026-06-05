from __future__ import annotations
import asyncio
from pathlib import Path
import httpx
from loguru import logger
from config.retries import DEFAULT_RETRY_BACKOFF_SECONDS
from config.schemas import ProfileConfig


class ImageService:
    def __init__(self, swarmui_base_url: str, output_dir: str):
        self.base_url = swarmui_base_url.rstrip("/")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def _get_session_id(self, client: httpx.AsyncClient) -> str:
        resp = await client.post(f"{self.base_url}/API/GetNewSession", json={})
        resp.raise_for_status()
        return resp.json()["session_id"]

    async def generate(self, image_prompt: str, profile: ProfileConfig, slot_id: str) -> str:
        """Generate an image and return the local file path."""
        tags = f"{profile.image_tags}, " if profile.image_tags else ""
        full_prompt = (
            f"<lora:{profile.lora.name}:{profile.lora.weight}>"
            f"{profile.lora.trigger_word}, {tags}{image_prompt}"
        )
        w, h = (int(x) for x in profile.image_dimensions.split("x"))

        attempts = len(DEFAULT_RETRY_BACKOFF_SECONDS) + 1
        data: dict | None = None
        for attempt in range(attempts):
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    session_id = await self._get_session_id(client)

                    payload = {
                        "session_id": session_id,
                        "images": 1,
                        "model": profile.image_model,
                        "prompt": full_prompt,
                        "width": w,
                        "height": h,
                    }

                    resp = await client.post(f"{self.base_url}/API/GenerateText2Image", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                break
            except httpx.HTTPError as exc:
                if attempt >= attempts - 1:
                    logger.error(f"[IMAGE {slot_id}] generate failed after {attempts} attempts: {exc}")
                    raise
                wait = DEFAULT_RETRY_BACKOFF_SECONDS[attempt]
                logger.warning(
                    f"[IMAGE {slot_id}] attempt {attempt + 1}/{attempts} failed ({exc}); "
                    f"retrying in {wait}s"
                )
                await asyncio.sleep(wait)

        assert data is not None  # break above guarantees this
        images = data.get("images", [])
        if not images:
            raise RuntimeError("SwarmUI returned no images")

        # Images are returned as URL paths (e.g. "View/img.png"), not base64
        img_url = f"{self.base_url}/{images[0]}"
        image_data: bytes | None = None
        for attempt in range(attempts):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    img_resp = await client.get(img_url)
                    img_resp.raise_for_status()
                    image_data = img_resp.content
                break
            except httpx.HTTPError as exc:
                if attempt >= attempts - 1:
                    logger.error(f"[IMAGE {slot_id}] download failed after {attempts} attempts: {exc}")
                    raise
                wait = DEFAULT_RETRY_BACKOFF_SECONDS[attempt]
                logger.warning(
                    f"[IMAGE {slot_id}] download attempt {attempt + 1}/{attempts} failed ({exc}); "
                    f"retrying in {wait}s"
                )
                await asyncio.sleep(wait)

        assert image_data is not None
        out_path = self.output_dir / f"{slot_id}.png"
        try:
            out_path.write_bytes(image_data)
        except OSError as exc:
            logger.error(f"[IMAGE {slot_id}] failed to write image file: {exc}")
            raise RuntimeError(f"Failed to write image file at {out_path}: {exc}") from exc
        return str(out_path)
