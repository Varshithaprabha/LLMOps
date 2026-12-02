"""Central configuration loader."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Load KEY=VALUE lines from .env (without overriding variables already set)."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = v.strip().strip('"').strip("'")
            if v and v != "your-key-here":
                os.environ.setdefault(k.strip(), v)


_load_dotenv()


@lru_cache(maxsize=1)
def load_config() -> dict:
    path = Path(os.environ.get("LLMOPS_CONFIG", ROOT / "config" / "config.yaml"))
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Environment overrides (12-factor style) for deployment without editing files
    if os.environ.get("LLMOPS_PROVIDER"):
        cfg["llm"]["provider"] = os.environ["LLMOPS_PROVIDER"]
    if os.environ.get("LLMOPS_MODEL"):
        cfg["llm"][cfg["llm"]["provider"]]["model"] = os.environ["LLMOPS_MODEL"]
    if os.environ.get("LLMOPS_PROMPT_VERSION"):
        cfg["prompt"]["active_version"] = os.environ["LLMOPS_PROMPT_VERSION"]
    return cfg


def path(rel: str) -> Path:
    """Resolve a config-relative path against the project root."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p
