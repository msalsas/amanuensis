"""Composition root — constructs all application dependencies.

This module is the single place where concrete classes are wired together.
Entry points (main_batch.py, main_dispatcher.py, main_reply_listener.py)
should only call AppContainer.for_*() and use the returned container.

Adding a new dependency means:
1. Adding an attribute to the class
2. Constructing it in the for_* factory method
3. Passing it through constructor parameters where used
"""
from __future__ import annotations
import os

from config.protocols import SupportsAdapter
from config.settings import settings
from config.schemas import ProfileConfig
from core.profile_loader import load_profile
from core.brain import Brain
from core.story_enricher import StoryEnricher
from social.mastodon_publisher import MastodonPublisher
from social.bluesky_publisher import BlueskyPublisher
from social.base_publisher import Publisher
from services.memory_service import MemoryService
from services.image_gen import ImageService
from services.notification import TelegramNotifier
from services.queue_service import QueueService
from services.comment_service import CommentService
from social.mastodon_comment_fetcher import MastodonCommentFetcher
from social.bluesky_comment_fetcher import BlueskyCommentFetcher


class AppContainer:
    """Holds all application dependencies for a single profile run.

    Each for_*() classmethod constructs a fresh container with the right
    configuration for its mode of operation.
    """

    def __init__(
        self,
        profile_name: str,
        profile: ProfileConfig,
        memory_service: MemoryService,
        brain: Brain | None = None,
        image_service: ImageService | None = None,
        adapters: list[SupportsAdapter] | None = None,
        queue_service: QueueService | None = None,
        notifier: TelegramNotifier | None = None,
        publishers: list[Publisher] | None = None,
        comment_service: CommentService | None = None,
        mastodon_fetcher: MastodonCommentFetcher | None = None,
        bluesky_fetcher: BlueskyCommentFetcher | None = None,
        story_enricher: StoryEnricher | None = None,
    ):
        self.profile_name = profile_name
        self.profile = profile
        self.memory_service = memory_service
        self.brain = brain
        self.image_service = image_service
        self.adapters = adapters or []
        self.queue_service = queue_service
        self.notifier = notifier
        self.publishers = publishers or []
        self.comment_service = comment_service
        self.mastodon_fetcher = mastodon_fetcher
        self.bluesky_fetcher = bluesky_fetcher
        self.story_enricher = story_enricher

    @classmethod
    async def for_batch(
        cls, profile_name: str | None = None, trace: bool = False, dry_run: bool = False
    ) -> "AppContainer":
        """Construct container for daily batch generation mode."""
        profile_name = profile_name or settings.active_profile

        profile = load_profile(profile_name)

        db_path = f"profiles/{profile_name}/memory.sqlite"
        memory_svc = MemoryService(db_path=db_path)
        await memory_svc.init_db()

        brain = Brain(
            profile=profile,
            memory_service=memory_svc,
            lmstudio_base_url=settings.lmstudio_base_url,
            profile_slug=profile_name,
            trace=trace,
        )

        image_svc = ImageService(
            swarmui_base_url=settings.swarmui_base_url,
            output_dir=f"profiles/{profile_name}/generated",
        )

        from adapters.hn_adapter import HNAdapter
        from adapters.lobsters_adapter import LobstersAdapter
        from adapters.ask_hn_adapter import AskHNAdapter
        from adapters.bearblog_adapter import BearBlogAdapter

        adapters = [HNAdapter(), LobstersAdapter(), BearBlogAdapter(), AskHNAdapter()]

        story_enricher = StoryEnricher(
            call_lm=brain._call_lm,
            cache_dir=f"profiles/{profile_name}/.url_cache",
        )

        queue_svc = None
        notifier = None
        if not dry_run:
            queue_svc = QueueService(db_path=f"profiles/{profile_name}/queue.sqlite")
            await queue_svc.init_db()
            notifier = TelegramNotifier(
                bot_token=settings.telegram_bot_token,
                chat_id=settings.telegram_chat_id,
            )

        return cls(
            profile_name=profile_name,
            profile=profile,
            memory_service=memory_svc,
            brain=brain,
            image_service=image_svc,
            adapters=adapters,
            queue_service=queue_svc,
            notifier=notifier,
            story_enricher=story_enricher,
        )

    @staticmethod
    def _resolve_credentials(profile_name: str, profile: ProfileConfig) -> tuple[str, str, str, str]:
        """Resolve Mastodon and Bluesky credentials from profile.social or settings/env.

        Returns (mastodon_url, mastodon_token, bluesky_handle, bluesky_password).
        Any empty string means the credential is not configured.
        """
        prefix = profile_name.upper()
        mastodon_url = (
            (profile.social.mastodon_instance_url if profile.social else "")
            or settings.mastodon_instance_url
        )
        mastodon_token = os.getenv(f"{prefix}_MASTODON_ACCESS_TOKEN") or settings.mastodon_access_token
        bluesky_handle = (
            (profile.social.bluesky_handle if profile.social else "")
            or settings.bluesky_handle
        )
        bluesky_pw = os.getenv(f"{prefix}_BLUESKY_APP_PASSWORD") or settings.bluesky_app_password
        return mastodon_url, mastodon_token, bluesky_handle, bluesky_pw

    @classmethod
    async def for_dispatcher(
        cls, profile_name: str | None = None, dry_run: bool = False
    ) -> "AppContainer":
        """Construct container for dispatcher (publishing) mode.

        `dry_run` is accepted for parity with other for_*() methods but the dispatcher
        needs queue_service in both modes (it polls due posts and updates their status).
        """
        profile_name = profile_name or settings.active_profile

        profile = load_profile(profile_name)

        db_path = f"profiles/{profile_name}/memory.sqlite"
        memory_svc = MemoryService(db_path=db_path)
        await memory_svc.init_db()

        mastodon_url, mastodon_token, bluesky_handle, bluesky_pw = cls._resolve_credentials(
            profile_name, profile
        )

        publishers: list[Publisher] = []
        if mastodon_url and mastodon_token:
            publishers.append(
                MastodonPublisher(
                    instance_url=mastodon_url,
                    access_token=mastodon_token,
                    memory_service=memory_svc,
                    profile=profile,
                )
            )
        if bluesky_handle and bluesky_pw:
            publishers.append(
                BlueskyPublisher(
                    handle=bluesky_handle,
                    app_password=bluesky_pw,
                    memory_service=memory_svc,
                )
            )

        queue_svc = QueueService(db_path=f"profiles/{profile_name}/queue.sqlite")
        await queue_svc.init_db()

        return cls(
            profile_name=profile_name,
            profile=profile,
            memory_service=memory_svc,
            queue_service=queue_svc,
            publishers=publishers,
        )

    @classmethod
    async def for_telegram_listener(
        cls, profile_name: str | None = None
    ) -> "AppContainer":
        """Construct container for Telegram callback listener."""
        profile_name = profile_name or settings.active_profile

        profile = load_profile(profile_name)

        memory_svc = MemoryService(db_path=f"profiles/{profile_name}/memory.sqlite")
        await memory_svc.init_db()

        queue_svc = QueueService(db_path=f"profiles/{profile_name}/queue.sqlite")
        await queue_svc.init_db()

        comment_svc = CommentService(db_path=f"profiles/{profile_name}/comments.sqlite")
        await comment_svc.init_db()

        brain = Brain(
            profile=profile,
            memory_service=memory_svc,
            lmstudio_base_url=settings.lmstudio_base_url,
            profile_slug=profile_name,
        )

        image_svc = ImageService(
            swarmui_base_url=settings.swarmui_base_url,
            output_dir=f"profiles/{profile_name}/generated",
        )

        notifier = TelegramNotifier(
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
        )

        mastodon_url, mastodon_token, bluesky_handle, bluesky_pw = cls._resolve_credentials(
            profile_name, profile
        )

        publishers: list[Publisher] = []
        if mastodon_url and mastodon_token:
            publishers.append(
                MastodonPublisher(
                    instance_url=mastodon_url,
                    access_token=mastodon_token,
                    memory_service=memory_svc,
                    profile=profile,
                )
            )
        if bluesky_handle and bluesky_pw:
            publishers.append(
                BlueskyPublisher(
                    handle=bluesky_handle,
                    app_password=bluesky_pw,
                    memory_service=memory_svc,
                )
            )

        return cls(
            profile_name=profile_name,
            profile=profile,
            memory_service=memory_svc,
            brain=brain,
            image_service=image_svc,
            queue_service=queue_svc,
            notifier=notifier,
            publishers=publishers,
            comment_service=comment_svc,
        )

    @classmethod
    async def for_reply_listener(
        cls, profile_name: str | None = None
    ) -> "AppContainer":
        """Construct container for reply comment polling mode."""
        profile_name = profile_name or settings.active_profile

        profile = load_profile(profile_name)

        memory_db = f"profiles/{profile_name}/memory.sqlite"
        memory_svc = MemoryService(db_path=memory_db)
        await memory_svc.init_db()

        comment_db = f"profiles/{profile_name}/comments.sqlite"
        comment_svc = CommentService(db_path=comment_db)
        await comment_svc.init_db()

        brain = Brain(
            profile=profile,
            memory_service=memory_svc,
            lmstudio_base_url=settings.lmstudio_base_url,
            profile_slug=profile_name,
        )

        notifier = TelegramNotifier(
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
        )

        mastodon_url, mastodon_token, bluesky_handle, bluesky_pw = cls._resolve_credentials(
            profile_name, profile
        )

        mastodon_fetcher = None
        if mastodon_url and mastodon_token:
            mastodon_fetcher = MastodonCommentFetcher(
                instance_url=mastodon_url,
                access_token=mastodon_token,
            )

        bluesky_fetcher = None
        if bluesky_handle and bluesky_pw:
            bluesky_fetcher = BlueskyCommentFetcher(
                handle=bluesky_handle,
                app_password=bluesky_pw,
            )

        return cls(
            profile_name=profile_name,
            profile=profile,
            memory_service=memory_svc,
            brain=brain,
            comment_service=comment_svc,
            notifier=notifier,
            mastodon_fetcher=mastodon_fetcher,
            bluesky_fetcher=bluesky_fetcher,
        )
