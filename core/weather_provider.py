from __future__ import annotations

import httpx
from config.settings import settings


class WeatherProvider:
    """Fetches weather for a profile's location via OpenWeatherMap API.

    Returns a short snippet like "22°C, scattered clouds" or empty string on failure.
    No httpx mocking needed in tests — just inject the provider instance.
    """

    def __init__(self, location: str, api_key: str | None = None) -> None:
        self.location = location
        # Explicitly check for None so empty string is preserved (no fallback to settings)
        self.api_key = api_key if api_key is not None else settings.weather_api_key

    async def fetch(self) -> str:
        """Return a short weather snippet, or empty string on any failure."""
        if not self.api_key:
            return ""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    "https://api.openweathermap.org/data/2.5/weather",
                    params={"q": self.location, "appid": self.api_key, "units": "metric"},
                )
                resp.raise_for_status()
                data = resp.json()
            temp = round(data["main"]["temp"])
            desc = data["weather"][0]["description"]
            return f"{temp}°C, {desc}"
        except Exception:
            return ""
