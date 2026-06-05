"""Tests for core/post_validator.py — grounding and self-critique passes."""
from __future__ import annotations
from datetime import datetime, timezone

import pytest

from config.schemas import RawStory
from core.post_validator import (
    ValidationResult,
    regex_prescreen,
    self_critique_raw,
    validate_grounding,
)


def _story(summary: str | None = "A rust crate for parsing CSV files.") -> RawStory:
    return RawStory(
        id="abc",
        title="csv-rs released v0.3",
        url="https://example.com/csv-rs",
        source="hn",
        category="TECH",
        fetched_at=datetime.now(tz=timezone.utc),
        summary=summary,
    )


def _stub_lm(reply: str):
    async def _call(system: str, user: str) -> str:
        return reply
    return _call


# ── regex_prescreen ──────────────────────────────────────────────────────────

def test_prescreen_flags_fabricated_file_path():
    result = regex_prescreen("uses /src/ad_serving.rs:line 42", _story("Article about ChatGPT ads."))
    assert result.grounded is False
    assert any("ad_serving.rs" in c for c, _ in result.failed_claims)


def test_prescreen_passes_when_path_present_in_source():
    result = regex_prescreen(
        "the bug is in /src/foo.rs:42",
        _story("The maintainer admits /src/foo.rs:42 is broken."),
    )
    assert result.grounded is True


def test_prescreen_flags_fabricated_version():
    result = regex_prescreen("jemalloc v5.2 leaks blocks", _story("a memory allocator post"))
    assert result.grounded is False
    assert any("v5.2" in c for c, _ in result.failed_claims)


def test_prescreen_does_not_flag_protocol_versions():
    """HTTP/1.1 and similar should not trip the version regex."""
    result = regex_prescreen("uses HTTP/1.1 instead of HTTP/2", _story("a protocol post"))
    assert result.grounded is True


def test_prescreen_flags_fabricated_error_code():
    result = regex_prescreen("got error E0432 unresolved import", _story("a cargo gripe"))
    assert result.grounded is False


def test_prescreen_clean_post_passes():
    result = regex_prescreen("Cargo's resolver is too aggressive about minor versions.", _story())
    assert result.grounded is True


def test_prescreen_flags_path_without_leading_slash():
    """src/ui/editor/selection.go:42 — no leading slash but still a fake path."""
    result = regex_prescreen("In src/ui/editor/selection.go:42, it uses unsafe.Pointer", _story())
    assert result.grounded is False


def test_prescreen_flags_markdown_file_line():
    """/registry.md:18 — markdown file:line refs were slipping through."""
    result = regex_prescreen("/registry.md:18 proposes HTTP PUT", _story())
    assert result.grounded is False


def test_prescreen_flags_c_file_line():
    """src/fcgi_protocol.c:12-45 — .c was already covered, regression test."""
    result = regex_prescreen("In src/fcgi_protocol.c:12-45, it uses raw memory copies", _story())
    assert result.grounded is False


# ── validate_grounding ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_grounding_all_claims_grounded_returns_pass():
    reply = '[{"claim": "rust", "grounded": true, "reason": "story is about a rust crate"}]'
    result = await validate_grounding("post about rust", _story(), _stub_lm(reply))
    assert result.grounded is True
    assert result.failed_claims == []


@pytest.mark.asyncio
async def test_grounding_flags_hallucinated_file_path():
    reply = (
        '[{"claim": "src/hal/usb.rs:124", "grounded": false, '
        '"reason": "story does not mention USB or that file path"}]'
    )
    result = await validate_grounding("hot take", _story(), _stub_lm(reply))
    assert result.grounded is False
    assert len(result.failed_claims) == 1
    assert "src/hal/usb.rs:124" in result.failed_claims[0][0]
    assert "do not invent" in result.feedback


@pytest.mark.asyncio
async def test_grounding_handles_json_in_code_fence():
    reply = '```json\n[{"claim": "x", "grounded": false, "reason": "y"}]\n```'
    result = await validate_grounding("post", _story(), _stub_lm(reply))
    assert result.grounded is False


@pytest.mark.asyncio
async def test_grounding_soft_passes_on_parse_error():
    """Validator flakiness should not block the pipeline."""
    result = await validate_grounding("post", _story(), _stub_lm("not json at all"))
    assert result.grounded is True
    assert result.error is not None and "parse_error" in result.error


@pytest.mark.asyncio
async def test_grounding_soft_passes_on_lm_error():
    async def _broken(system: str, user: str) -> str:
        raise RuntimeError("LM down")
    result = await validate_grounding("post", _story(), _broken)
    assert result.grounded is True
    assert result.error is not None and "lm_error" in result.error


@pytest.mark.asyncio
async def test_grounding_general_knowledge_claim_passes():
    reply = '[{"claim": "Python has a GIL", "grounded": true, "reason": "general knowledge"}]'
    result = await validate_grounding("post", _story(), _stub_lm(reply))
    assert result.grounded is True


@pytest.mark.asyncio
async def test_grounding_no_body_only_structural_claims_allowed():
    """When story has no body, file paths should be flagged. Validator output drives this."""
    reply = (
        '[{"claim": "VibeProcessor class", "grounded": false, '
        '"reason": "no body to verify class names"}]'
    )
    result = await validate_grounding("post", _story(summary=None), _stub_lm(reply))
    assert result.grounded is False


# ── self_critique_raw ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_self_critique_all_correct_passes():
    reply = '[{"claim": "Rust panics on OOB", "correct": true, "reason": "documented behavior"}]'
    result = await self_critique_raw("Rust panics on OOB index access.", _stub_lm(reply))
    assert result.grounded is True


@pytest.mark.asyncio
async def test_self_critique_empty_list_passes():
    """No specific claims listed → vague-but-OK; pass."""
    result = await self_critique_raw("a vague mood post", _stub_lm("[]"))
    assert result.grounded is True


@pytest.mark.asyncio
async def test_self_critique_flags_wrong_version():
    reply = (
        '[{"claim": "QMK v5.2", "correct": false, '
        '"reason": "QMK is on 0.x, no v5.2 exists"}]'
    )
    result = await self_critique_raw("QMK v5.2 broke my layout", _stub_lm(reply))
    assert result.grounded is False
    # Pre-screen catches "v5.2" before the LLM is consulted, which is fine —
    # we just want the post flagged.
    assert any("v5.2" in c or "QMK" in c for c, _ in result.failed_claims)


@pytest.mark.asyncio
async def test_self_critique_soft_passes_on_lm_error():
    async def _broken(system: str, user: str) -> str:
        raise RuntimeError("LM down")
    result = await self_critique_raw("post", _broken)
    assert result.grounded is True
    assert result.error is not None


@pytest.mark.asyncio
async def test_self_critique_retries_on_parse_error_then_passes():
    calls = {"n": 0}

    async def _flaky(system: str, user: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "not json"
        return '[{"claim": "x", "correct": true, "reason": "y"}]'

    result = await self_critique_raw("post", _flaky)
    assert result.grounded is True
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_grounding_retries_on_parse_error_then_flags():
    calls = {"n": 0}

    async def _flaky(system: str, user: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "totally not json"
        return '[{"claim": "fake.rs:124", "grounded": false, "reason": "not in body"}]'

    result = await validate_grounding("post", _story(), _flaky)
    assert calls["n"] == 2
    assert result.grounded is False
