"""Tests for services/image_gen.py."""
import pytest
import httpx
from unittest.mock import patch
from config.schemas import ProfileConfig

BASE_URL = "http://localhost:7801"
MOCK_SESSION_RESPONSE = {"session_id": "test-session-abc123"}
MOCK_IMAGE_PATH = "View/test_image.png"
MOCK_IMAGE_BYTES = b"\x89PNG\r\n\x1a\n"  # minimal PNG header


def make_profile() -> ProfileConfig:
    return ProfileConfig(
        name="AlexaPavlova",
        handle="@alexa_pavlova",
        location="Berlin, Germany",
        lora={"name": "41ex4_p4v10v4", "trigger_word": "41ex4_p4v10v4", "weight": 0.3},
        image_dimensions="1024x1024",
        image_tags="short hair, blonde hair",
        system_prompt_template="system_prompt.j2",
        mood_templates={"tech": "tech_critique.j2", "personal": "lifestyle.j2", "raw": "raw_thought.j2"},
        banned_topics=[],
        daily_slots=8,
        slot_distribution={"tech": 5, "personal": 2, "raw": 1},
        posting_windows=[{"start": "09:00", "end": "10:30"}],
    )


@pytest.mark.asyncio
async def test_image_gen_returns_path(tmp_path):
    from services.image_gen import ImageService
    import respx
    import os

    profile = make_profile()
    svc = ImageService(swarmui_base_url=BASE_URL, output_dir=str(tmp_path))

    async with respx.mock(assert_all_called=False) as mock:
        mock.post(f"{BASE_URL}/API/GetNewSession").mock(
            return_value=httpx.Response(200, json=MOCK_SESSION_RESPONSE)
        )
        mock.post(f"{BASE_URL}/API/GenerateText2Image").mock(
            return_value=httpx.Response(200, json={"images": [MOCK_IMAGE_PATH]})
        )
        mock.get(f"{BASE_URL}/{MOCK_IMAGE_PATH}").mock(
            return_value=httpx.Response(200, content=MOCK_IMAGE_BYTES)
        )
        path = await svc.generate("A Rust developer at a terminal", profile, slot_id="slot_001")

    assert path.endswith("slot_001.png")
    assert os.path.exists(path)


@pytest.mark.asyncio
async def test_image_gen_raises_on_empty_images_list(tmp_path):
    """SwarmUI returning an empty images list must raise RuntimeError, not silently write nothing."""
    from services.image_gen import ImageService
    import respx

    profile = make_profile()
    svc = ImageService(swarmui_base_url=BASE_URL, output_dir=str(tmp_path))

    async with respx.mock(assert_all_called=False) as mock:
        mock.post(f"{BASE_URL}/API/GetNewSession").mock(
            return_value=httpx.Response(200, json=MOCK_SESSION_RESPONSE)
        )
        mock.post(f"{BASE_URL}/API/GenerateText2Image").mock(
            return_value=httpx.Response(200, json={"images": []})
        )
        with pytest.raises(RuntimeError, match="no images"):
            await svc.generate("a prompt", profile, slot_id="slot_err")


@pytest.mark.asyncio
async def test_image_gen_payload_includes_lora(tmp_path):
    from services.image_gen import ImageService
    import respx
    import json

    profile = make_profile()
    svc = ImageService(swarmui_base_url=BASE_URL, output_dir=str(tmp_path))

    captured = {}

    def capture_generate(request):
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"images": [MOCK_IMAGE_PATH]})

    async with respx.mock(assert_all_called=False) as mock:
        mock.post(f"{BASE_URL}/API/GetNewSession").mock(
            return_value=httpx.Response(200, json=MOCK_SESSION_RESPONSE)
        )
        mock.post(f"{BASE_URL}/API/GenerateText2Image").mock(side_effect=capture_generate)
        mock.get(f"{BASE_URL}/{MOCK_IMAGE_PATH}").mock(
            return_value=httpx.Response(200, content=MOCK_IMAGE_BYTES)
        )
        await svc.generate("terminal scene", profile, slot_id="slot_002")

    assert captured.get("session_id") == "test-session-abc123"
    prompt = captured.get("prompt", "")
    assert "<lora:41ex4_p4v10v4:0.3>" in prompt
    assert "41ex4_p4v10v4" in prompt
    assert "short hair" in prompt
    assert "blonde hair" in prompt
    assert "loras" not in captured
    assert captured.get("width") == 1024
    assert captured.get("height") == 1024


@pytest.mark.asyncio
async def test_image_gen_retries_on_swarmui_failure_then_succeeds(tmp_path):
    """SwarmUI briefly down → retry per DEFAULT_RETRY_BACKOFF_SECONDS, then succeed."""
    from services.image_gen import ImageService
    from config.retries import DEFAULT_RETRY_BACKOFF_SECONDS
    import respx

    profile = make_profile()
    svc = ImageService(swarmui_base_url=BASE_URL, output_dir=str(tmp_path))

    calls = {"n": 0}

    def flaky_session(request):
        calls["n"] += 1
        if calls["n"] < 2:
            raise httpx.ConnectError("swarmui down")
        return httpx.Response(200, json=MOCK_SESSION_RESPONSE)

    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    with patch("services.image_gen.asyncio.sleep", side_effect=fake_sleep):
        async with respx.mock(assert_all_called=False) as mock:
            mock.post(f"{BASE_URL}/API/GetNewSession").mock(side_effect=flaky_session)
            mock.post(f"{BASE_URL}/API/GenerateText2Image").mock(
                return_value=httpx.Response(200, json={"images": [MOCK_IMAGE_PATH]})
            )
            mock.get(f"{BASE_URL}/{MOCK_IMAGE_PATH}").mock(
                return_value=httpx.Response(200, content=MOCK_IMAGE_BYTES)
            )
            path = await svc.generate("a prompt", profile, slot_id="slot_retry")

    assert path.endswith("slot_retry.png")
    assert calls["n"] == 2
    assert sleeps == [DEFAULT_RETRY_BACKOFF_SECONDS[0]]


@pytest.mark.asyncio
async def test_image_gen_gives_up_after_exhausting_retries(tmp_path):
    """Persistent SwarmUI failure should raise after all retries exhausted."""
    from services.image_gen import ImageService
    from config.retries import DEFAULT_RETRY_BACKOFF_SECONDS
    import respx

    profile = make_profile()
    svc = ImageService(swarmui_base_url=BASE_URL, output_dir=str(tmp_path))

    calls = {"n": 0}

    def always_fails(request):
        calls["n"] += 1
        raise httpx.ConnectError("swarmui down")

    async def fake_sleep(seconds):
        pass

    with patch("services.image_gen.asyncio.sleep", side_effect=fake_sleep):
        async with respx.mock(assert_all_called=False) as mock:
            mock.post(f"{BASE_URL}/API/GetNewSession").mock(side_effect=always_fails)
            with pytest.raises(httpx.ConnectError):
                await svc.generate("a prompt", profile, slot_id="slot_fail")

    assert calls["n"] == len(DEFAULT_RETRY_BACKOFF_SECONDS) + 1
