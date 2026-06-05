"""Tests for core/lm_client.py — 4 tests covering success, retry backoff, failure, trace."""
import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

from core.lm_client import LMClient


MOCK_RESPONSE = {"choices": [{"message": {"content": "Rust does it again."}}]}


@pytest.mark.asyncio
async def test_lm_client_success():
    """Successful LM call returns the model's response."""
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        client = LMClient(base_url="http://localhost:1234")
        result = await client.call("system", "user")

    assert result == "Rust does it again."


@pytest.mark.asyncio
async def test_lm_client_retries_then_succeeds():
    """Transient failure → retry per backoff schedule, then succeed."""
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("server down")
        return httpx.Response(200, json=MOCK_RESPONSE)

    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(side_effect=flaky)

        with patch("core.lm_client.asyncio.sleep", side_effect=fake_sleep):
            client = LMClient(base_url="http://localhost:1234")
            result = await client.call("system", "user")

    assert result == "Rust does it again."
    assert calls["n"] == 3
    from config.retries import DEFAULT_RETRY_BACKOFF_SECONDS
    assert sleeps == list(DEFAULT_RETRY_BACKOFF_SECONDS[:2])


@pytest.mark.asyncio
async def test_lm_client_gives_up_after_retries():
    """Persistent failure raises after all retries exhausted."""
    calls = {"n": 0}

    def always_fails(request):
        calls["n"] += 1
        raise httpx.ConnectError("server down")

    async def fake_sleep(seconds):
        pass  # don't actually sleep in tests

    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(side_effect=always_fails)

        with patch("core.lm_client.asyncio.sleep", side_effect=fake_sleep):
            client = LMClient(base_url="http://localhost:1234")
            with pytest.raises(httpx.ConnectError):
                await client.call("system", "user")

    assert calls["n"] == 4  # 1 initial + 3 retries


@pytest.mark.asyncio
async def test_lm_client_trace_mode():
    """When trace=True, call count increments and responses are logged."""
    async with respx.mock(assert_all_called=False) as mock:
        mock.post("http://localhost:1234/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=MOCK_RESPONSE)
        )
        client = LMClient(base_url="http://localhost:1234", trace=True)
        await client.call("system", "user")

    assert client._lm_call_count == 1
