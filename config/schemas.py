from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel


class PostAction(str, Enum):
    """Telegram callback action identifiers.

    Shared between notification.py (which builds inline keyboard buttons) and
    main_telegram_listener.py (which parses them). Adding a new action only
    requires adding an enum value — both locations use the same string.
    """
    APPROVE = "APPROVE"
    NO_IMAGE = "NO_IMAGE"
    CANCEL = "CANCEL"
    REGEN_TEXT = "REGEN_TEXT"
    REGEN_IMAGE = "REGEN_IMAGE"
    REPLY_APPROVE = "REPLY_APPROVE"
    REPLY_CANCEL = "REPLY_CANCEL"


class RawStory(BaseModel):
    id: str
    title: str
    url: str
    source: str
    category: Literal["TECH", "PERSONAL", "RAW"]
    fetched_at: datetime
    summary: Optional[str] = None
    body: Optional[str] = None
    points: int = 0


class Post(BaseModel):
    slot_id: str
    profile: str
    raw_story: RawStory
    refined_text: str
    mastodon_text: Optional[str] = None
    bluesky_text: Optional[str] = None
    image_prompt: Optional[str] = None
    image_path: Optional[str] = None
    scheduled_at: datetime
    status: Literal["PENDING", "APPROVED", "PUBLISHED", "FAILED", "CANCELLED"]


class Comment(BaseModel):
    comment_id: str
    platform: Literal["mastodon", "bluesky"]
    post_slot_id: str
    author_handle: str
    content: str
    bluesky_cid: str | None = None
    fetched_at: datetime
    in_reply_to_id: str


class PendingReply(BaseModel):
    reply_id: str
    comment_id: str
    post_slot_id: str
    platform: Literal["mastodon", "bluesky"]
    reply_text: str
    status: Literal["PENDING_APPROVAL", "APPROVED", "PUBLISHED", "FAILED", "CANCELLED"] = "PENDING_APPROVAL"
    created_at: datetime


class LoraConfig(BaseModel):
    name: str
    trigger_word: str
    weight: float


class SocialConfig(BaseModel):
    mastodon_instance_url: str = ""
    bluesky_handle: str = ""


class ProfileConfig(BaseModel):
    name: str
    handle: str
    location: str
    lora: LoraConfig
    image_dimensions: str
    image_model: str = "Juggernaut_XL_-_Ragnarok_by_RunDiffusion.safetensors"
    image_tags: str = ""
    system_prompt_template: str
    mood_templates: dict[str, str]
    banned_topics: list[str]
    daily_slots: int
    slot_distribution: dict[str, int]
    posting_windows: list[dict[str, str]]
    raw_posting_windows: Optional[list[dict[str, str]]] = None
    nightlife_posting_windows: Optional[list[dict[str, str]]] = None
    timezone_label: str = "UTC"
    pronouns: dict[str, str] = {"possessive": "their"}
    weekend_morning_skip_before_utc: Optional[int] = None
    raw_thought_topics: list[str] = []
    condense_voice: Optional[str] = None
    banned_hashtags: list[str] = []
    hashtag_allowlist: list[str] = []
    banned_phrases: list[str] = []
    interests: list[str] = []
    angles: list[str] = []
    social: Optional[SocialConfig] = None


# ── Value objects for publisher results ─────────────────────────────────


@dataclass(frozen=True)
class PublishResult:
    """Value object returned by Publisher.publish / publish_reply.

    Replaces side-channel attributes. Adding a new platform only requires
    returning a new PublishResult — zero changes to callers.
    """
    platform: str
    platform_id: str
    url: str
    cid: str | None = None


@dataclass(frozen=True)
class ReplyContext:
    """Reference info needed by a publisher to create a threaded reply.

    Mastodon uses only `parent_uri` (its `in_reply_to_id`).
    Bluesky uses all four fields — root and parent can differ in nested threads.
    """
    parent_uri: str
    root_uri: str = ""
    root_cid: str | None = None
    parent_cid: str | None = None
