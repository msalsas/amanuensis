from __future__ import annotations

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    lmstudio_base_url: str = ""
    swarmui_base_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    mastodon_instance_url: str = ""
    mastodon_access_token: str = ""
    bluesky_handle: str = ""
    bluesky_app_password: str = ""
    active_profile: str = "alexa"
    weather_api_key: str = ""
    lmstudio_timeout: float = 300.0

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
