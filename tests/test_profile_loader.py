"""Tests for core/profile_loader.py — written before implementation (TDD)."""
import pytest
from pydantic import ValidationError


def test_load_profile_alexa_valid():
    from core.profile_loader import load_profile
    config = load_profile("alexa")
    assert config.name == "AlexaPavlova"
    assert config.handle == "@alexa_pavlova"
    assert config.daily_slots == 8
    assert sum(config.slot_distribution.values()) == config.daily_slots


def test_load_profile_slot_distribution_sums_to_daily_slots():
    from core.profile_loader import load_profile
    config = load_profile("alexa")
    total = sum(config.slot_distribution.values())
    assert total == config.daily_slots, f"slot_distribution sum {total} != daily_slots {config.daily_slots}"


def test_load_profile_lora_fields():
    from core.profile_loader import load_profile
    config = load_profile("alexa")
    assert config.lora.name == "41ex4_p4v10v4-000010"
    assert config.lora.trigger_word == "41ex4_p4v10v4"
    assert config.lora.weight == 0.3


def test_load_profile_has_posting_windows():
    from core.profile_loader import load_profile
    config = load_profile("alexa")
    assert len(config.posting_windows) == 8
    for window in config.posting_windows:
        assert "start" in window
        assert "end" in window


def test_load_profile_unknown_raises_file_not_found():
    from core.profile_loader import load_profile
    with pytest.raises(FileNotFoundError):
        load_profile("nonexistent_profile_xyz")


def test_load_profile_missing_required_field_raises_validation_error(tmp_path, monkeypatch):
    """A profile YAML with a missing required field should raise ValidationError."""
    import yaml
    import core.profile_loader as pl

    profile_dir = tmp_path / "profiles" / "bad_profile"
    profile_dir.mkdir(parents=True)
    bad_yaml = {
        "name": "BadProfile",
        "handle": "@bad",
        "location": "Nowhere",
        "lora": {"name": "x", "trigger_word": "x", "weight": 0.1},
        "image_dimensions": "512x512",
        "system_prompt_template": "system_prompt.j2",
        "mood_templates": {},
        "banned_topics": [],
        # missing: daily_slots, slot_distribution, posting_windows
    }
    (profile_dir / "identity.yaml").write_text(yaml.dump(bad_yaml))
    # Patch PROFILES_DIR to point at tmp_path/profiles
    monkeypatch.setattr(pl, "PROFILES_DIR", tmp_path / "profiles")
    with pytest.raises(ValidationError):
        pl.load_profile("bad_profile")
