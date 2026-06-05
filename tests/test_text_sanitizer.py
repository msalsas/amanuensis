"""Tests for core/text_sanitizer.py — 8 unit tests covering each function with edge cases."""
import pytest
from core.text_sanitizer import (
    clean_post_text,
    clean_image_prompt,
    strip_hashtags,
    strip_banned_hashtags,
    truncate_to,
    enforce_hashtag_whitelist,
    cap_hashtag_count,
    strip_banned_phrases,
    repair_orphan_openers,
    cap_opening_tic,
    strip_persona_byline,
    strip_slot_id_leaks,
)


# ── clean_post_text ──────────────────────────────────────────────────────────

def test_clean_post_text_strips_preamble():
    """Model intros like 'here is' or 'sure,' should be removed."""
    assert clean_post_text("here is my take on Rust\nit's fast") == "it's fast"
    assert clean_post_text("sure, here's the thing\nRust wins") == "Rust wins"


def test_clean_post_text_strips_meta_lines():
    """Meta lines like '500 chars limit reached' should be removed."""
    text = "here is a post\nlimiting response to keep it short\nmore content"
    result = clean_post_text(text)
    assert "limiting response" not in result


def test_clean_post_text_strips_angle_bracket_char_count():
    """The model sometimes emits '<25 chars>' as a self-annotation — strip it."""
    text = "Real post body that says something useful.\n\n<25 chars>"
    result = clean_post_text(text)
    assert "<25 chars>" not in result
    assert "Real post body" in result


def test_clean_post_text_removes_urls():
    """URLs copied from the story prompt should be stripped."""
    text = "great take https://example.com/rust #rustlang"
    result = clean_post_text(text)
    assert "https://example.com/rust" not in result
    assert "#rustlang" in result


def test_clean_post_text_collapses_whitespace():
    """After URL removal, runs of spaces must collapse so text reads cleanly."""
    assert clean_post_text("hello https://x.com world") == "hello world"
    assert clean_post_text("a https://one.com b https://two.com c") == "a b c"


# ── clean_image_prompt ───────────────────────────────────────────────────────

def test_clean_image_prompt_strips_preamble():
    """Model preamble should be removed from image prompts."""
    result = clean_image_prompt("sure, here's an image prompt:\nmoody lighting")
    assert result == "moody lighting"


# ── strip_hashtags ───────────────────────────────────────────────────────────

def test_strip_hashtags_removes_all():
    """All hashtags should be removed from reply text."""
    result = strip_hashtags("cool post #firstworlddevproblems #rustlang")
    assert "#" not in result
    assert "cool post" in result


# ── strip_banned_hashtags ────────────────────────────────────────────────────

def test_strip_banned_keeps_allowed():
    """Banned hashtags removed, allowed ones kept."""
    text = "great take #MondayMotivation #rustlang #WFH"
    result = strip_banned_hashtags(text, ["MondayMotivation", "WFH"])
    assert "#MondayMotivation" not in result
    assert "#WFH" not in result
    assert "#rustlang" in result


def test_strip_banned_is_case_insensitive():
    """Banning 'MondayMotivation' should remove '#mondaymotivation'."""
    text = "post body #mondaymotivation"
    result = strip_banned_hashtags(text, ["MondayMotivation"])
    assert "#mondaymotivation" not in result


# ── truncate_to ──────────────────────────────────────────────────────────────

def test_truncate_under_limit():
    """Text under limit should be unchanged."""
    assert truncate_to("hello world", 280) == "hello world"


def test_truncate_over_limit_at_word_boundary():
    """Text over limit should be truncated at word boundary, never exceed limit."""
    result = truncate_to("word " * 100, 300)
    assert len(result) <= 300
    assert not result.endswith(" ")


# ── enforce_hashtag_whitelist ────────────────────────────────────────────────

def test_whitelist_strips_unlisted_tags():
    text = "great post #rustlang #aicode #659"
    result = enforce_hashtag_whitelist(text, ["rustlang", "linux"])
    assert "#rustlang" in result
    assert "#aicode" not in result
    assert "#659" not in result


def test_whitelist_empty_allowlist_passes_through():
    text = "post #foo #bar"
    assert enforce_hashtag_whitelist(text, []) == text


def test_whitelist_is_case_insensitive():
    result = enforce_hashtag_whitelist("post #RustLang", ["rustlang"])
    assert "#RustLang" in result


# ── cap_hashtag_count ────────────────────────────────────────────────────────

def test_cap_hashtag_count_keeps_first_n():
    text = "body #one #two #three #four"
    result = cap_hashtag_count(text, max_n=2)
    assert "#one" in result
    assert "#two" in result
    assert "#three" not in result
    assert "#four" not in result


def test_cap_hashtag_count_under_limit_passes_through():
    assert cap_hashtag_count("body #one", max_n=2) == "body #one"


# ── strip_banned_phrases ─────────────────────────────────────────────────────

def test_strip_banned_phrases_drops_whole_sentence():
    text = "Rust is fast. The real story is async runtime. Check the bench."
    result = strip_banned_phrases(text, ["the real story"])
    assert "the real story" not in result.lower()
    assert "Rust is fast" in result
    assert "Check the bench" in result


def test_strip_banned_phrases_empty_list_passes_through():
    text = "Anything goes here."
    assert strip_banned_phrases(text, []) == text


def test_strip_banned_phrases_case_insensitive():
    text = "Claims to be fast. Actually slow."
    result = strip_banned_phrases(text, ["claims to"])
    assert "Claims to" not in result
    assert "Actually slow" in result


# ── repair_orphan_openers ────────────────────────────────────────────────────

def test_repair_orphan_opener_strips_dangling_the():
    text = "I opened The protocol. Wrote a parser in 4 hours. Done."
    result = repair_orphan_openers(text)
    assert not result.lower().startswith("i opened the")
    assert "Wrote a parser" in result


def test_repair_orphan_opener_strips_dot_form():
    text = "I opened. Then closed it."
    result = repair_orphan_openers(text)
    assert "Then closed it" in result
    assert not result.lower().startswith("i opened.")


def test_repair_orphan_opener_leaves_normal_text_alone():
    text = "Rust panics on out-of-bounds. Always."
    assert repair_orphan_openers(text) == text


# ── cap_opening_tic ──────────────────────────────────────────────────────────

def test_cap_opening_tic_strips_when_overused():
    text = "I opened the readme and laughed."
    recent = ["I opened the docs", "I opened a PR", "I opened the issue"]
    result = cap_opening_tic(text, recent, tic="I opened", threshold=2, window=5)
    assert not result.lower().startswith("i opened")
    assert "laughed" in result


def test_cap_opening_tic_keeps_when_within_threshold():
    text = "I opened the readme and laughed."
    recent = ["I opened the docs"]
    result = cap_opening_tic(text, recent, tic="I opened", threshold=2, window=5)
    assert result == text


def test_cap_opening_tic_no_match_passes_through():
    text = "Rust panics on OOB."
    recent = ["I opened the docs"] * 5
    assert cap_opening_tic(text, recent) == text


# ── strip_slot_id_leaks ──────────────────────────────────────────────────────

def test_strip_slot_id_parenthesized():
    text = "Open hardware died decades ago.\n(slot_010_9f3e2a)"
    result = strip_slot_id_leaks(text)
    assert "slot_010" not in result
    assert "Open hardware died decades ago" in result


def test_strip_slot_id_bare_form():
    result = strip_slot_id_leaks("see slot_007_abc for context")
    assert "slot_007" not in result


def test_strip_slot_id_leaves_clean_text_alone():
    text = "Just a normal post about Rust."
    assert strip_slot_id_leaks(text) == text


# ── strip_persona_byline ─────────────────────────────────────────────────────

def test_strip_persona_byline_removes_first_line():
    text = "AlexaPavlova\nThe open hardware movement?\nDied decades ago."
    result = strip_persona_byline(text, "AlexaPavlova")
    assert not result.startswith("AlexaPavlova")
    assert "open hardware" in result


def test_strip_persona_byline_handles_trailing_punctuation():
    text = "AlexaPavlova:\nbody"
    assert strip_persona_byline(text, "AlexaPavlova") == "body"


def test_strip_persona_byline_does_not_strip_mentions_in_body():
    """A mention of the name later in the post must be preserved."""
    text = "Some critique here.\nSigned, AlexaPavlova."
    result = strip_persona_byline(text, "AlexaPavlova")
    assert "AlexaPavlova" in result


def test_strip_persona_byline_empty_name_passes_through():
    text = "AlexaPavlova\nbody"
    assert strip_persona_byline(text, "") == text
