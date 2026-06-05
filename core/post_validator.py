"""LLM-based post validators — anti-hallucination and self-critique.

Phase 1: `validate_grounding` checks tech/personal posts against the source story
and flags fabricated technical specifics (file paths, line numbers, class names,
languages, version numbers, protocol claims).

Phase 2: `self_critique_raw` runs a senior-engineer review pass on raw thoughts
that have no story to ground against, catching well-formed-but-wrong claims.

Both validators take a `call_lm(system, user) -> str` callable so tests can stub
the LM transport without touching Brain internals.
"""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from loguru import logger

from config.schemas import RawStory


CallLM = Callable[[str, str], Awaitable[str]]


@dataclass(frozen=True)
class ValidationResult:
    """Result of a post validation pass.

    `failed_claims` is a list of (claim_quote, reason) for ungrounded specifics.
    `error` is set when the validator itself failed (JSON parse error, LM error)
    — callers should treat that as a soft pass to avoid blocking on validator
    flakiness.
    """
    grounded: bool
    failed_claims: list[tuple[str, str]] = field(default_factory=list)
    error: str | None = None

    @property
    def feedback(self) -> str:
        """Render failed claims as feedback to inject into a regen prompt."""
        if not self.failed_claims:
            return ""
        bullets = [f"- '{q}' — {r}" for q, r in self.failed_claims]
        return "Previous attempt fabricated these details, do not invent:\n" + "\n".join(bullets)


_GROUNDING_SYSTEM = (
    "You are a fact-checker for a social media post about a source story. "
    "Your ONLY job is to flag fabricated NAMED SPECIFICS — concrete identifiers "
    "with a verifiable form. Vague opinions, qualitative critiques, and the "
    "writer's voice are NOT your concern; ignore them entirely. Output ONLY a "
    "JSON list. No prose."
)


def _build_grounding_user(post: str, story: RawStory) -> str:
    body = story.summary or "(no body — only title and URL available)"
    return (
        "Source story:\n"
        f"TITLE: {story.title}\n"
        f"URL: {story.url}\n"
        f"BODY: {body}\n\n"
        "Post:\n"
        f"{post}\n\n"
        "List ONLY claims that contain NAMED SPECIFICS — things with a verifiable "
        "form, such as:\n"
        "- file paths or line numbers (foo.rs:42, /src/x.go)\n"
        "- function, class, or variable names (`HashMap::new`, `parse_json`)\n"
        "- version numbers (v1.2.3, Python 3.10, Rust 1.79)\n"
        "- named tools, libraries, products, or APIs attributed to the story\n"
        "- quoted error messages or code listings\n"
        "- numeric facts (\"adds 80ms overhead\", \"10^-9 precision\")\n"
        "- specific dates or historical claims\n\n"
        "DO NOT list opinions, vague descriptors, or qualitative critiques — "
        "those are the writer's voice, not factual claims. Examples to IGNORE: "
        "\"lacks API\", \"clean code\", \"way too many JSON blobs\", "
        "\"oversimplified\", \"fear-mongering\", \"buzzword bingo\", "
        "\"reached new level\", \"affiliate spam\", \"real learning requires X\".\n\n"
        "Tools and commands that are general knowledge (e.g. `docker system df`, "
        "`git push`, `grep`) are GROUNDED — they exist; you don't need the BODY "
        "to confirm them.\n\n"
        "For each remaining named specific, output one JSON object:\n"
        "{\"claim\": \"<short verbatim quote>\", "
        "\"grounded\": true, "
        "\"reason\": \"<one short sentence>\"}\n\n"
        "Rules for `grounded`:\n"
        "- TRUE if BODY mentions the specific OR it is undergrad-level CS "
        "general knowledge (e.g. 'Python has a GIL', 'TCP is reliable').\n"
        "- FALSE only when the named specific is invented — not in BODY and "
        "not real-world general knowledge.\n"
        "- If BODY is '(no body — only title and URL available)', the TITLE is "
        "the only ground truth — invented specifics beyond the TITLE are FALSE.\n\n"
        "If there are no named specifics worth checking, output []. "
        "Output ONLY the JSON list. The first character must be '['."
    )


def _extract_json_list(text: str) -> list[dict]:
    """Pull a JSON list out of model output, tolerating ```json fences and prose.

    Models occasionally emit two arrays back-to-back ('[]\\n```json\\n[]') or
    follow the array with trailing prose. We use json.JSONDecoder.raw_decode
    to consume the FIRST valid JSON array from the first '[' onward, ignoring
    anything after it.
    """
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start = text.find("[")
    if start != -1:
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
            if isinstance(value, list):
                return value
        except json.JSONDecodeError:
            pass
    # Fall back to a single object — wrap.
    obj_start = text.find("{")
    if obj_start != -1:
        try:
            value, _ = json.JSONDecoder().raw_decode(text[obj_start:])
            if isinstance(value, dict):
                return [value]
        except json.JSONDecodeError:
            pass
    raise ValueError("no JSON list found in validator output")


async def _try_parse(call_lm: CallLM, system: str, user: str) -> tuple[list[dict] | None, str | None]:
    """Single LM call + JSON extraction. Returns (items, error) — exactly one is None."""
    try:
        raw = await call_lm(system, user)
    except Exception as e:
        return None, f"lm_error: {e!r}"
    try:
        return _extract_json_list(raw), None
    except (ValueError, json.JSONDecodeError) as e:
        return None, f"parse_error: {e!r} | raw={raw[:200]!r}"


# ── Regex pre-screen for high-risk fabrications ─────────────────────────────
#
# Hermes-as-judge has a blind spot for plausible-sounding specifics like
# `/src/foo.rs:42` and `v0.8.x` — the model can't tell they're invented because
# they look exactly like real code-talk. The pre-screen is deterministic: for
# each high-risk pattern we find in the post, the matched substring must also
# appear (case-insensitive) in story.title or story.summary, otherwise we
# flag without consulting the LLM. Saves a round-trip and never miscalls
# these fabrications.

_HIGH_RISK_PATTERNS: list[tuple[str, re.Pattern]] = [
    # src/foo/bar.rs, /lib/x.py, /pkg/y.go — directory-rooted file paths.
    # Matches with or without leading slash; the negative lookbehind blocks
    # mid-word matches like "thirdpartysrc/...".
    ("file_path", re.compile(r"\b(?:src|lib|cmd|pkg|internal|app|hal|core|api|tests?)/[\w./\-]+\.\w+")),
    # foo.rs:124, foo.py:42, foo.rs:line 42  (file:line refs).
    # Extension list covers source-code, configs, and docs since hallucinated
    # `/registry.md:18` was observed in the wild.
    ("file_line", re.compile(
        r"\b[\w\-]+\.(?:rs|py|js|ts|tsx|go|c|cpp|cc|h|hpp|java|rb|sh|bash|yml|yaml|toml|json|md|txt|conf|cfg|ini|lock)"
        r"[:\s]\s*(?:line\s*)?\d+\b"
    )),
    # v5.2, v0.8.x, v1.79.0  (version tags) — but not "HTTP/1.1" or "WebSocket"
    ("version", re.compile(r"(?<![/A-Za-z])v\d+\.\d+(?:\.[\w]+)?\b")),
    # `error EXXXX:` style compiler error codes
    ("error_code", re.compile(r"\berror\s+[A-Z]\d{3,4}\b")),
]


def _norm_haystack(*texts: str | None) -> str:
    """Lowercased concatenation of all source-text fields, for substring checks."""
    return " ".join(t.lower() for t in texts if t)


def regex_prescreen(post: str, story: RawStory) -> ValidationResult:
    """Deterministic check for suspicious specifics that don't appear in the source.

    Returns grounded=True if no high-risk patterns are found, or every match
    also appears in title/summary. Returns grounded=False with a failed_claim
    per pattern that has no grounding in the source.
    """
    haystack = _norm_haystack(story.title, story.summary)
    failed: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, pattern in _HIGH_RISK_PATTERNS:
        for m in pattern.finditer(post):
            match = m.group(0)
            key = match.lower()
            if key in seen:
                continue
            seen.add(key)
            if key not in haystack:
                failed.append((match, f"{label} not present in source title/body"))
    return ValidationResult(grounded=not failed, failed_claims=failed)


async def validate_grounding(
    post: str,
    story: RawStory,
    call_lm: CallLM,
) -> ValidationResult:
    """Run an LLM grounding pass on `post` against `story`.

    Tries once, retries once on JSON parse failure with a stricter "JSON only"
    nudge before giving up and soft-passing. LM transport errors soft-pass
    immediately to avoid blocking on validator flakiness.

    Runs a regex pre-screen first — if it catches obvious fabrications
    (file paths, version tags, error codes not in the source), we fail
    immediately without burning an LLM call.
    """
    pre = regex_prescreen(post, story)
    if not pre.grounded:
        logger.warning(f"[validator] regex pre-screen flagged: {[c for c, _ in pre.failed_claims]}")
        return pre

    system = _GROUNDING_SYSTEM
    user = _build_grounding_user(post, story)

    items, err = await _try_parse(call_lm, system, user)
    if items is None and err and err.startswith("parse_error"):
        logger.warning(f"[validator] First parse failed; retrying with stricter nudge. {err}")
        retry_user = (
            user
            + "\n\nIMPORTANT: Your previous response was not valid JSON. "
            "Output ONLY a JSON list. The first character must be '['. "
            "Do not include comments, markdown, or prose."
        )
        items, err = await _try_parse(call_lm, system, retry_user)

    if items is None:
        logger.warning(f"[validator] Soft-pass: {err}")
        return ValidationResult(grounded=True, error=err)

    failed: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("grounded") is False:
            claim = str(item.get("claim", ""))[:200]
            reason = str(item.get("reason", ""))[:200]
            failed.append((claim, reason))

    return ValidationResult(grounded=not failed, failed_claims=failed)


_SELF_CRITIQUE_SYSTEM = (
    "You are a senior systems engineer reviewing a short personal observation. "
    "Your ONLY job is to flag NAMED SPECIFICS that are factually wrong — "
    "fabricated versions, fake tool flags, misattributed behavior. Personal "
    "opinions and qualitative complaints are NOT your concern; ignore them. "
    "Output ONLY a JSON list. No prose."
)


def _build_self_critique_user(post: str) -> str:
    return (
        "Observation:\n"
        f"{post}\n\n"
        "List ONLY claims that contain NAMED SPECIFICS:\n"
        "- version numbers (e.g. 'QMK v5.2', 'Rust 1.79')\n"
        "- specific tool flag or command behavior (e.g. 'sox -t wav --resample-lanczos 2')\n"
        "- file, function, or config names\n"
        "- protocol or API claims\n"
        "- numeric facts ('took 5 minutes for 2 seconds of audio')\n\n"
        "DO NOT list opinions or vague complaints. Examples to IGNORE: "
        "\"this is annoying\", \"DAWs need better handling\", \"I tried for hours\", "
        "\"shows nothing out of place\", \"feels broken\".\n\n"
        "Real tools and their documented behavior are CORRECT (e.g. "
        "`docker system df`, `cargo update`, `git push`, `grep -r` — these exist; "
        "do not flag them).\n\n"
        "For each remaining named specific, output one JSON object:\n"
        "{\"claim\": \"<short verbatim quote>\", "
        "\"correct\": true, "
        "\"reason\": \"<one short sentence>\"}\n\n"
        "Rules:\n"
        "- correct=TRUE if the named specific is real and the claimed behavior "
        "is accurate.\n"
        "- correct=FALSE only if the specific is invented (a version that "
        "doesn't exist, a flag that isn't real, a misattributed cause).\n\n"
        "If there are no named specifics worth checking, output []. "
        "Output ONLY the JSON list starting with '['."
    )


async def self_critique_raw(post: str, call_lm: CallLM, story: RawStory | None = None) -> ValidationResult:
    """Phase 2 — structured self-critique for raw thoughts.

    The reviewer enumerates each specific claim and marks each correct or not.
    Returning a structured list (instead of "OK / one sentence") makes it harder
    for the model to wave through a wrong claim.

    For raw thoughts we run a stricter pre-screen: any high-risk specific
    (file path, version, error code) is flagged regardless of source, since
    raw thoughts have no real source to ground against — story.summary is
    just a topic seed like "memory allocation". If `story` is supplied we
    use it as a haystack; otherwise we use an empty haystack so any specific
    fails.
    """
    haystack_story = story or RawStory(
        id="_", title="", url="", source="internal", category="RAW",
        fetched_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        summary="",
    )
    pre = regex_prescreen(post, haystack_story)
    if not pre.grounded:
        logger.warning(f"[self-critique] regex pre-screen flagged: {[c for c, _ in pre.failed_claims]}")
        return pre

    system = _SELF_CRITIQUE_SYSTEM
    user = _build_self_critique_user(post)

    items, err = await _try_parse(call_lm, system, user)
    if items is None and err and err.startswith("parse_error"):
        logger.warning(f"[self-critique] First parse failed; retrying. {err}")
        retry_user = (
            user
            + "\n\nIMPORTANT: Your previous response was not valid JSON. "
            "Output ONLY a JSON list starting with '['."
        )
        items, err = await _try_parse(call_lm, system, retry_user)

    if items is None:
        logger.warning(f"[self-critique] Soft-pass: {err}")
        return ValidationResult(grounded=True, error=err)

    failed: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("correct") is False:
            claim = str(item.get("claim", ""))[:200]
            reason = str(item.get("reason", ""))[:200]
            failed.append((claim, reason))

    # Empty list → reviewer found no specific claims, treat as pass (vague but OK).
    return ValidationResult(grounded=not failed, failed_claims=failed)
