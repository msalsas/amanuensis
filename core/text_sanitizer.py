from __future__ import annotations
import re


# ── Compiled regex patterns ──────────────────────────────────────────────────

_PREAMBLE_RE = re.compile(
    r"^(here\s+is|here'?s|sure[,!]|certainly[,!]|of course[,!]|i'?ve created|below is|raw thought[:\s]?)",
    re.IGNORECASE,
)
_POSTAMBLE_RE = re.compile(
    r"(let me know|feel free|i can|modify|adjust|if you|would you like)",
    re.IGNORECASE,
)
_META_LINE_RE = re.compile(
    r"^(limiting response|character (count|limit)|note:|this (post|tweet|response) (is|has|contains)|word count"
    r"|\*\s*\d+\s*chars?|\*\s*note:"
    r"|[\(\[<]\d+\s*chars?[\)\]>]?"  # (500 chars), [500 chars...], <25 chars>
    r"|[\(\[<]condensed to \d+"  # [Condensed to 253 characters]
    r"|\d+\s*chars?\s*(limit|reached|used)"  # 500 chars limit reached
    r")",
    re.IGNORECASE,
)
_ASTERISK_ACTION_RE = re.compile(r"^\*[^*]+\*$")  # *scans post...* model role-play lines
_URL_RE = re.compile(r"https?://\S+")

# <output>...</output>, <summary>...</summary>, <post>...</post> — model wrapping its own response
_TAG_WRAP_RE = re.compile(r"^\s*<(\w+)>\s*(.*?)\s*</\1>\s*$", re.DOTALL)

# Emoji-as-XML tags the model occasionally emits in place of unicode emoji:
# <SCRATCHING_HEAD>, <EYEROLL>, <SHRUG/>, <thinking>, etc. Empty (no content),
# typically uppercase or single-word, used as bracketed expressions.
_EMOJI_TAG_RE = re.compile(r"<\s*/?[A-Za-z][A-Za-z0-9_]*\s*/?\s*>")

# Asterisk runs the model uses as self-censorship (****, ***, **) when it
# wants to write a word it thinks is forbidden. They appear as standalone
# tokens, not paired emphasis.
_ASTERISK_CENSOR_RE = re.compile(r"(?<!\*)\*{3,}(?!\*)")

# Trailing self-description paragraphs the model occasionally appends as a "summary of itself"
_META_DESCRIPTION_RE = re.compile(
    r"^\s*(a\s+(rant|post|thought|tweet|comment|note|message)\s+about|"
    r"this\s+(post|tweet|response|article|piece)|"
    r"the\s+(post|article|response|piece)\s+(focuses|argues|describes|critiques|highlights|emphasizes)|"
    r"article\s+(focuses|describes|reports|highlights)|"
    r"no\s+engineering\s+issues\s+detected|"
    r"this\s+isn'?t\s+my\s+field"
    r")",
    re.IGNORECASE,
)

# Curly-quote and straight-quote pairs that get used to wrap the whole post
_QUOTE_PAIRS = [
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),  # curly double
    ("‘", "’"),  # curly single
]


def _strip_wrapping_quotes(s: str) -> str:
    """Remove a leading-and-matching-trailing quote pair that wraps most of the post.

    Handles three cases the old naive `first==quote and last==quote` check misses:
    - Trailing hashtags or punctuation after the closing quote (`"text." #tag`).
    - Curly quotes (“ ”).
    - The closing quote sitting near (but not at) the end of the string.
    """
    s = s.strip()
    for open_q, close_q in _QUOTE_PAIRS:
        if not s.startswith(open_q):
            continue
        close_idx = s.rfind(close_q)
        if close_idx <= len(open_q):
            continue
        # Require the wrap to cover at least half the post so we don't accidentally
        # eat a short quoted phrase at the start.
        if (close_idx + len(close_q)) < len(s) * 0.5:
            continue
        inner = s[len(open_q):close_idx]
        trailing = s[close_idx + len(close_q):].strip()
        return (inner + (" " + trailing if trailing else "")).strip()
    return s


def _unwrap_tag(s: str) -> str:
    """If the entire post is wrapped in a single <foo>...</foo> tag, return the inner content."""
    m = _TAG_WRAP_RE.match(s)
    return m.group(2).strip() if m else s


# ── Pure text-cleaning utilities (no state, no I/O) ─────────────────────────

def clean_post_text(text: str) -> str:
    """Strip model meta-commentary lines and leaked URLs from post output."""
    # If the whole response is wrapped in <output>...</output> or similar, unwrap first.
    text = _unwrap_tag(text.strip())
    lines = text.strip().splitlines()
    while lines and _PREAMBLE_RE.match(lines[0].strip()):
        lines.pop(0)
    while lines and _POSTAMBLE_RE.search(lines[-1]):
        lines.pop()
    # Drop trailing paragraphs that are the model describing its own post in third person.
    while lines and _META_DESCRIPTION_RE.match(lines[-1].strip()):
        lines.pop()
    cleaned = [line for line in lines if not _META_LINE_RE.match(line.strip()) and not _ASTERISK_ACTION_RE.match(line.strip())]
    result = "\n".join(cleaned).strip()
    result = _strip_wrapping_quotes(result)
    # Strip emoji-as-XML tags (<SCRATCHING_HEAD/>, <EYEROLL>, <SHRUG>, <thinking>, ...).
    # The model emits these in place of unicode emoji or as stage directions.
    result = _EMOJI_TAG_RE.sub("", result)
    # Strip asterisk runs the model uses as self-censorship ("****", "***").
    result = _ASTERISK_CENSOR_RE.sub("", result)
    # Remove URLs copied from the story prompt — they don't belong in post text
    result = _URL_RE.sub("", result)
    # Collapse whitespace introduced by any of the strips above, then trim blank lines.
    result = re.sub(r"[ \t]{2,}", " ", result)
    result = re.sub(r"\n[ \t]*\n[ \t]*\n+", "\n\n", result).strip()
    return result


def clean_image_prompt(text: str) -> str:
    """Strip conversational preamble/postamble and surrounding quotes from image prompts."""
    lines = text.strip().splitlines()
    while lines and _PREAMBLE_RE.match(lines[0].strip()):
        lines.pop(0)
    while lines and _POSTAMBLE_RE.search(lines[-1]):
        lines.pop()
    result = "\n".join(lines).strip()
    if len(result) >= 2 and result[0] in ('"', "'") and result[-1] in ('"', "'"):
        result = result[1:-1].strip()
    return result


def strip_hashtags(text: str) -> str:
    """Remove hashtags from reply text — they look odd in conversational replies."""
    text = re.sub(r"\s*#\w+", "", text)
    return text.strip()


def strip_banned_hashtags(text: str, banned: list[str]) -> str:
    """Remove hashtags whose tag name matches any entry in `banned` (case-insensitive)."""
    if not banned:
        return text
    banned_lower = {b.lower().lstrip("#") for b in banned}
    def _repl(m: re.Match) -> str:
        return "" if m.group(1).lower() in banned_lower else m.group(0)
    text = re.sub(r"\s*#(\w+)", _repl, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


_HASHTAG_RE = re.compile(r"#(\w+)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def enforce_hashtag_whitelist(text: str, allowlist: list[str]) -> str:
    """Strip any hashtag whose tag name is not in `allowlist` (case-insensitive).

    If `allowlist` is empty, return text unchanged (no whitelist enforcement).
    """
    if not allowlist:
        return text
    allowed_lower = {a.lower().lstrip("#") for a in allowlist}

    def _repl(m: re.Match) -> str:
        return m.group(0) if m.group(1).lower() in allowed_lower else ""

    text = re.sub(r"\s*#(\w+)", _repl, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def cap_hashtag_count(text: str, max_n: int = 2) -> str:
    """Keep the first `max_n` hashtags; drop the rest."""
    seen = 0

    def _repl(m: re.Match) -> str:
        nonlocal seen
        seen += 1
        return m.group(0) if seen <= max_n else ""

    text = re.sub(r"\s*#\w+", _repl, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def strip_banned_phrases(text: str, phrases: list[str]) -> str:
    """Drop any sentence containing one of `phrases` (case-insensitive).

    Operates per line: each line is split into sentences, sentences containing
    a banned phrase are removed, surviving sentences are rejoined. Empty lines
    after stripping are dropped.
    """
    if not phrases:
        return text
    phrases_lower = [p.lower() for p in phrases]

    def _sentence_has_banned(s: str) -> bool:
        s_lower = s.lower()
        return any(p in s_lower for p in phrases_lower)

    out_lines: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            out_lines.append(line)
            continue
        sentences = _SENTENCE_SPLIT_RE.split(line)
        kept = [s for s in sentences if not _sentence_has_banned(s)]
        joined = " ".join(s.strip() for s in kept if s.strip())
        if joined:
            out_lines.append(joined)
    result = "\n".join(out_lines).strip()
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result


_ORPHAN_OPENER_RE = re.compile(
    r"^(I opened|I read|I tried|I checked)\s+(?:The\s+|A\s+|An\s+)?[.,;:]?\s*",
    re.IGNORECASE,
)
_ORPHAN_DOT_OPENER_RE = re.compile(
    r"^(I opened|I read|I tried|I checked)\s*[.!?]\s*",
    re.IGNORECASE,
)


def repair_orphan_openers(text: str) -> str:
    """Strip orphan opener fragments like 'I opened The' or 'I opened.' that
    leave the post starting mid-thought. We strip up to the next sentence
    boundary or the rest of the line if no following sentence exists.
    """
    stripped = text.lstrip()
    leading_ws_len = len(text) - len(stripped)
    leading_ws = text[:leading_ws_len]

    if _ORPHAN_DOT_OPENER_RE.match(stripped):
        stripped = _ORPHAN_DOT_OPENER_RE.sub("", stripped, count=1)
        return (leading_ws + stripped).strip()

    m = _ORPHAN_OPENER_RE.match(stripped)
    if m:
        rest = stripped[m.end():]
        # If what follows starts with a lowercase orphan word ("protocol", "post"),
        # strip up to the next sentence boundary; otherwise keep the rest.
        if rest and rest[0].islower():
            parts = _SENTENCE_SPLIT_RE.split(rest, maxsplit=1)
            if len(parts) == 2:
                return (leading_ws + parts[1]).strip()
            return ""
    return text


def cap_opening_tic(text: str, recent_openers: list[str], tic: str = "I opened", threshold: int = 2, window: int = 5) -> str:
    """Strip a recurring opener tic from the start of the post if it has appeared
    in more than `threshold` of the last `window` recent openers.

    `recent_openers` is a list of opening fragments from prior posts (most recent first
    or any order — only counts matter). Caller is responsible for tracking these.
    """
    if not text.strip().lower().startswith(tic.lower()):
        return text
    recent = recent_openers[:window] if recent_openers else []
    count = sum(1 for o in recent if o and o.lower().startswith(tic.lower()))
    if count <= threshold:
        return text
    pattern = re.compile(rf"^{re.escape(tic)}\s*[.,;:]?\s*", re.IGNORECASE)
    stripped = pattern.sub("", text.lstrip(), count=1)
    if stripped and stripped[0].islower():
        stripped = stripped[0].upper() + stripped[1:]
    return stripped.strip()


_SLOT_ID_RE = re.compile(r"[\(\[]?\s*\bslot_[0-9A-Za-z_]+\b\s*[\)\]]?")


def strip_slot_id_leaks(text: str) -> str:
    """Remove slot_id references that leak from memory_context into post text.

    `MemoryService.get_recent_context` formats lines as `slot_xxx: title — body`,
    and the model sometimes copies the slot_xxx prefix into its output. Strip
    bare or parenthesized forms.
    """
    text = _SLOT_ID_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_persona_byline(text: str, profile_name: str) -> str:
    """Remove a leading line that contains only the profile name (a byline leak).

    The model occasionally signs the post with the persona name on its own line.
    Only strips when the *first non-empty line* is essentially the persona name
    — leaves later mentions intact.
    """
    if not profile_name:
        return text
    lines = text.splitlines()
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        return text
    first = lines[i].strip().rstrip(":,.-—").strip()
    norm = lambda s: re.sub(r"\s+", "", s).lower()
    if norm(first) == norm(profile_name):
        del lines[i]
        # also drop a single blank line that may follow the byline
        if i < len(lines) and not lines[i].strip():
            del lines[i]
        return "\n".join(lines).strip()
    return text


_CONTROL_TOKEN_RE = re.compile(
    r"<\|[^|>\n]{0,40}\|>"
    r"|</?(?:end(?:[ _-](?:response|of[ _-]turn|of[ _-]text))?|eos|bos|redacted|assistant|user|system)>",
    re.IGNORECASE,
)


def strip_control_tokens(text: str) -> str:
    """Remove model chat-template / control tokens that leak into output.

    Matches '<|im_end|>', '<|eot_id|>', '<end response>', '<end>',
    '<end_of_turn>', '<eos>', '<REDACTED>', and similar — both pipe-delimited
    (Llama/Mistral style) and bare angle-bracket forms. Conservative on the
    bare form: only strips a known token list so legitimate angle-bracket
    text like '<button>' or '<div>' in code snippets is preserved.
    """
    text = _CONTROL_TOKEN_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_META_LEAK_RE = re.compile(
    r"\(\s*(?:word\s*count|words|chars?|characters?|hashtags?)\s*[:=]\s*\d+(?:\s*/\s*\d+)?\s*\)",
    re.IGNORECASE,
)


def strip_meta_leaks(text: str) -> str:
    """Remove parenthetical meta annotations the model sometimes appends.

    Examples: '(Word count: 65)', '(chars: 240)', '(hashtags: 1/2)'.
    These are scaffolding the model emits to "show its work" against the
    char_limit / hashtag rules in the prompt — never meant to be published.
    """
    text = _META_LEAK_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


_CLOCK_RE = re.compile(
    r"(?:\b\d{1,2}:\d{2}\s?(?:AM|PM|am|pm)?\b|\b\d{1,2}\s?(?:AM|PM|am|pm|a\.m\.|p\.m\.)\b)"
)


def strip_clock_times(text: str) -> str:
    """Remove clock-time tokens — for nightlife mode where the prompt forbids them.

    The nightlife prompt asks for late-night atmosphere shown through detail,
    not a clock readout. The model still emits things like '3 AM' or '02:14'
    despite the prompt rule; this strips them deterministically.
    """
    text = _CLOCK_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([,.!?;])", r"\1", text)
    return text.strip()


def truncate_to(text: str, limit: int) -> str:
    """Hard truncate at word boundary to `limit` chars."""
    text = text.strip()
    if len(text) <= limit:
        return text
    truncated = text[:limit]
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated.rstrip()
