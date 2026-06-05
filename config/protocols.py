"""Protocol interfaces for decoupled dependency typing.

These structural Protocols replace bare `typing.Any` annotations in
BatchFactory and other places where concrete types were used only as
black boxes with a small set of methods.

Adding a new implementation is trivial — any class that satisfies the
protocol can be injected without importing the concrete class.
"""
from __future__ import annotations
from datetime import datetime
from typing import Protocol, Sequence

from config.schemas import Post, ProfileConfig, RawStory


class SupportsBrain(Protocol):
    """Methods on Brain that BatchFactory calls."""

    async def generate_platform_text(
        self,
        story: RawStory,
        mood: str,
        platform: str,
        scheduled_at: datetime | None = None,
        char_limit: int | None = None,
    ) -> str: ...

    async def condense_to(self, text: str, max_chars: int) -> str: ...

    async def generate_image_prompt(self, post_text: str, mood: str = "raw") -> str: ...


class SupportsImageGeneration(Protocol):
    """Methods on ImageService that BatchFactory calls."""

    async def generate(
        self, image_prompt: str, profile: ProfileConfig, slot_id: str
    ) -> str: ...


class SupportsAdapter(Protocol):
    """Methods called on each adapter in BatchFactory.create_batch()."""

    async def fetch(self, limit: int = 15) -> list[RawStory]: ...


class SupportsMemoryStore(Protocol):
    """Minimal memory service interface used by BatchFactory."""

    async def get_recent_raw_titles(self, n: int = 30) -> list[str]: ...
