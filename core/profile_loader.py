from __future__ import annotations

from pathlib import Path
import yaml
from config.schemas import ProfileConfig

_REPO_ROOT = Path(__file__).parent.parent
PROFILES_DIR = _REPO_ROOT / "profiles"


def load_profile(profile_name: str) -> ProfileConfig:
    """Load and validate a profile from profiles/{name}/identity.yaml."""
    profile_path = PROFILES_DIR / profile_name / "identity.yaml"
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    with profile_path.open() as f:
        data = yaml.safe_load(f)
    return ProfileConfig.model_validate(data)
