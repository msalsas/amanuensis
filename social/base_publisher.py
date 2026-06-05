from __future__ import annotations
from abc import ABC, abstractmethod
from config.schemas import Post, PublishResult, PendingReply, ReplyContext


class Publisher(ABC):
    """Abstract base for social media publishers.

    Both publish() and publish_reply() return a PublishResult.
    publish_reply takes a uniform ReplyContext — platform-specific fields
    that don't apply (e.g. CIDs for Mastodon) are simply ignored.

    Concrete subclasses MUST set `platform` to a string matching
    PendingReply.platform / Comment.platform values.
    """
    platform: str = ""

    @abstractmethod
    async def publish(self, post: Post) -> PublishResult: ...

    @abstractmethod
    async def publish_reply(self, reply: PendingReply, ctx: ReplyContext) -> PublishResult: ...
