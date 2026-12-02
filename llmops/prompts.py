"""Prompt registry, versioning, handbook-driven prompt generation and canary routing.

Run:  python -m llmops.prompts            -> writes prompts/generated/system_prompt_<ver>.md
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import yaml

from .config import ROOT, load_config


@dataclass(frozen=True)
class Prompt:
    version: str
    text: str

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:10]


def _registry() -> dict:
    return yaml.safe_load((ROOT / "prompts" / "registry.yaml").read_text(encoding="utf-8"))["prompts"]


def topic_map(section_titles: list[str]) -> str:
    """Turn handbook section titles into the topic list injected into the system prompt."""
    skip = ("christ (deemed", "student handbook")
    titles = [t for t in section_titles if not t.lower().startswith(skip)]
    return "\n".join(f"- {t}" for t in titles)


def load_prompt(version: str, section_titles: list[str]) -> Prompt:
    reg = _registry()
    if version not in reg:
        raise KeyError(f"Prompt version '{version}' not in registry: {list(reg)}")
    template = (ROOT / reg[version]["file"]).read_text(encoding="utf-8")
    return Prompt(version, template.replace("{{HANDBOOK_TOPICS}}", topic_map(section_titles)).strip())


def choose_version(session_id: str | None = None) -> str:
    """Active version, or the canary version for a sticky % of sessions (A/B testing)."""
    pcfg = load_config()["prompt"]
    canary, pct = pcfg.get("canary_version"), pcfg.get("canary_percent", 0)
    if canary and pct:
        bucket = int(hashlib.md5((session_id or str(random.random())).encode()).hexdigest(), 16) % 100
        if bucket < pct:
            return canary
    return pcfg["active_version"]


def build_user_message(question: str, chunks: list[dict]) -> str:
    """User turn = retrieved handbook context + question (kept out of the cached system prompt)."""
    ctx = "\n\n".join(f'<excerpt section="{c["section"]}">\n{c["text"]}\n</excerpt>' for c in chunks)
    return (
        f"<handbook_context>\n{ctx or '(no relevant excerpts found)'}\n</handbook_context>\n\n"
        f"<student_question>\n{question}\n</student_question>"
    )


if __name__ == "__main__":
    from .retriever import Retriever

    titles = Retriever().section_titles()
    out_dir = ROOT / "prompts" / "generated"
    out_dir.mkdir(exist_ok=True)
    for ver in _registry():
        p = load_prompt(ver, titles)
        (out_dir / f"system_prompt_{ver}.md").write_text(p.text + "\n", encoding="utf-8")
        print(f"Generated {ver} (sha={p.sha}) -> prompts/generated/system_prompt_{ver}.md")
