from __future__ import annotations
import asyncio
import httpx
from loguru import logger
from config.retries import DEFAULT_RETRY_BACKOFF_SECONDS
from config.settings import settings


class LMClient:
    """HTTP transport and retry logic for LMStudio API calls.

    Accepts an injected httpx.AsyncClient for testability.
    Tests can pass a mock client or use respx mocks cleanly.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:1234",
        http_client: httpx.AsyncClient | None = None,
        trace: bool = False,
    ) -> None:
        self.base_url = base_url
        self._client = http_client or httpx.AsyncClient(timeout=settings.lmstudio_timeout)
        self.trace = trace
        self._lm_call_count = 0

    async def call(self, system: str, user: str) -> str:
        """Make an LMStudio API call with retry/backoff logic.

        Returns the cleaned response string from the model.
        Raises on persistent failure after all retries exhausted.
        """
        self._lm_call_count += 1
        call_n = self._lm_call_count

        if self.trace:
            logger.info(
                f"[LM CALL #{call_n}] ── SYSTEM PROMPT ({len(system)} chars) ──\n{system}"
            )
            logger.info(
                f"[LM CALL #{call_n}] ── USER PROMPT ({len(user)} chars) ──\n{user}"
            )

        attempts = len(DEFAULT_RETRY_BACKOFF_SECONDS) + 1
        for attempt in range(attempts):
            try:
                resp = await self._client.post(
                    f"{self.base_url}/v1/chat/completions",
                    json={
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "temperature": 0.8,
                        "max_tokens": 2048,
                    },
                )
                resp.raise_for_status()
                break
            except httpx.HTTPError as exc:
                if attempt >= attempts - 1:
                    logger.error(f"[LM CALL #{call_n}] failed after {attempts} attempts: {exc}")
                    raise
                wait = DEFAULT_RETRY_BACKOFF_SECONDS[attempt]
                logger.warning(
                    f"[LM CALL #{call_n}] attempt {attempt + 1}/{attempts} failed ({exc}); "
                    f"retrying in {wait}s"
                )
                await asyncio.sleep(wait)

        try:
            data = resp.json()
            result = data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as exc:
            logger.error(
                f"[LM CALL #{call_n}] malformed response from LMStudio: {exc} — "
                f"body preview: {resp.text[:200]}"
            )
            raise RuntimeError(
                f"Malformed response from LMStudio at {self.base_url}: {exc}. "
                f"Response body (first 200 chars): {resp.text[:200]!r}"
            ) from exc

        if self.trace:
            logger.info(
                f"[LM CALL #{call_n}] ── RESPONSE ({len(result)} chars) ──\n{result}"
            )

        return result

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()
