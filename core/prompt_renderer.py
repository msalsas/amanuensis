from __future__ import annotations
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from config.schemas import ProfileConfig, RawStory


# Resolve relative to project root
_REPO_ROOT = Path(__file__).parent.parent
PROFILES_DIR = _REPO_ROOT / "profiles"


class PromptRenderer:
    """Owns all Jinja environment setup and template loading.

    Construct once at the composition root with a profile_slug; never
    construct inside Brain or other callers. This eliminates the
    'profile_slug footgun' where each Brain instance could pick up
    a different slug.

    `system_template` is the profile-configured system prompt template
    (e.g. "system_prompt.j2") — it must come from `profile.system_prompt_template`,
    not be hardcoded.

    `post_template_fallback` is the default mood template when the requested
    mood isn't found in `profile.mood_templates`.  Override this to change
    the fallback for a specific profile.
    """

    def __init__(self, profile_slug: str, system_template: str = "system_prompt.j2", post_template_fallback: str = "tech_critique.j2") -> None:
        self.profile_slug = profile_slug
        self.system_template = system_template
        self.post_template_fallback = post_template_fallback
        prompt_dir = PROFILES_DIR / profile_slug / "prompts"
        if not prompt_dir.exists():
            raise FileNotFoundError(
                f"Prompt directory not found: {prompt_dir}. "
                f"Pass profile_slug= matching the profiles/ subdirectory name."
            )
        self.jinja_env = Environment(loader=FileSystemLoader(str(prompt_dir)))

    # ── system prompt rendering ────────────────────────────────────────

    def render_system(
        self,
        memory_context: str = "",
        local_time: str = "",
        weather_snippet: str = "",
    ) -> str:
        """Render the configured system prompt template with optional context variables."""
        tmpl = self.jinja_env.get_template(self.system_template)
        return tmpl.render(
            memory_context=memory_context,
            local_time=local_time,
            weather_snippet=weather_snippet,
        )

    # ── user prompt rendering for platform posts ───────────────────────

    def render_user_post(
        self,
        mood: str,
        profile: ProfileConfig,
        story: RawStory | None,
        local_time: str,
        weather_snippet: str,
        memory_context: str,
        char_limit: int,
    ) -> str:
        """Render the user-facing post template (mood-specific or fallback)."""
        template_name = profile.mood_templates.get(mood, self.post_template_fallback)
        tmpl = self.jinja_env.get_template(template_name)
        return tmpl.render(
            profile=profile,
            story=story,
            local_time=local_time,
            weather_snippet=weather_snippet,
            memory_context=memory_context,
            char_limit=char_limit,
        )

    # ── relevance check rendering ──────────────────────────────────────

    def render_relevance_check(self, post_text: str, comment_content: str) -> str:
        """Render the relevance-check template."""
        tmpl = self.jinja_env.get_template("relevance_check.j2")
        return tmpl.render(post_text=post_text, comment_content=comment_content)

    # ── reply rendering ────────────────────────────────────────────────

    def render_reply(self, platform: str, post_text: str, comment_content: str) -> tuple[str, str]:
        """Render the reply template.

        Returns (system_text, user_text). Falls back to reply.j2 if
        {platform}_reply.j2 doesn't exist.
        """
        system_text = self.render_system()
        platform_template = f"{platform}_reply.j2"
        try:
            reply_tmpl = self.jinja_env.get_template(platform_template)
        except Exception:
            reply_tmpl = self.jinja_env.get_template("reply.j2")
        user_text = reply_tmpl.render(post_text=post_text, comment_content=comment_content)
        return system_text, user_text
