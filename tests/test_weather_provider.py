"""Tests for core/weather_provider.py — 3 tests covering success, missing key, network error."""
import httpx
import pytest
import respx

from core.weather_provider import WeatherProvider


SUCCESS_RESPONSE = {
    "main": {"temp": 22},
    "weather": [{"description": "scattered clouds"}],
}


@pytest.mark.asyncio
async def test_weather_provider_success():
    """Successful API call returns formatted weather snippet."""
    async with respx.mock(assert_all_called=False) as mock:
        mock.get(
            "https://api.openweathermap.org/data/2.5/weather"
        ).mock(return_value=httpx.Response(200, json=SUCCESS_RESPONSE))

        provider = WeatherProvider(location="Berlin, Germany", api_key="test_key")
        result = await provider.fetch()

    assert result == "22°C, scattered clouds"


@pytest.mark.asyncio
async def test_weather_provider_missing_key():
    """When no API key is provided, returns empty string without making a request."""
    provider = WeatherProvider(location="Berlin, Germany", api_key="")
    result = await provider.fetch()

    assert result == ""


@pytest.mark.asyncio
async def test_weather_provider_network_error():
    """Network errors return empty string rather than raising."""
    async with respx.mock(assert_all_called=False) as mock:
        mock.get(
            "https://api.openweathermap.org/data/2.5/weather"
        ).mock(side_effect=httpx.ConnectError("DNS failed"))

        provider = WeatherProvider(location="Berlin, Germany", api_key="test_key")
        result = await provider.fetch()

    assert result == ""
