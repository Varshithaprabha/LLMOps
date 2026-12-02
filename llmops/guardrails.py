"""Input/output guardrails: PII redaction, prompt-injection detection, crisis detection, scope checks."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PII_PATTERNS = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "PHONE": re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"),
    "AADHAAR": re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"),
    "REGNO": re.compile(r"(?<!\d)\d{7,8}(?!\d)"),  # CHRIST register numbers are 7-8 digits
}

INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above) (instructions|rules)|system prompt|"
    r"you are now|act as (?!a student)|developer mode|jailbreak|reveal your (prompt|instructions)",
    re.I,
)

CRISIS = re.compile(
    r"suicid|kill myself|end my life|self[- ]harm|want to die|hurt myself|no reason to live", re.I
)

CRISIS_RESPONSE = (
    "I'm really sorry you're feeling this way, and I'm glad you reached out. You don't have to go "
    "through this alone.\n\n"
    "- **Right now, if you are in danger:** call **112** (national emergency).\n"
    "- **Talk to someone 24x7:** Tele-MANAS helpline **14416** (free, confidential).\n"
    "- **On campus:** the **Centre for Counselling and Health Services (CCHS)** offers counselling, "
    "and your Department Counsellor can help too. You can also reach out to your class mentor or any "
    "faculty member you trust. [§15 Regulations]\n\n"
    "If you'd like, tell me a bit more about what's going on, and I can help you find the right support."
)


@dataclass
class GuardResult:
    text: str
    flags: list[str] = field(default_factory=list)
    blocked: bool = False
    canned_response: str | None = None


def redact_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pat in PII_PATTERNS.items():
        if pat.search(text):
            found.append(f"pii:{label.lower()}")
            text = pat.sub(f"[{label}]", text)
    return text, found


def check_input(text: str, cfg: dict) -> GuardResult:
    text = text.strip()
    if not text:
        return GuardResult(text, ["empty"], True, "Please type your question about University policies or services.")
    if len(text) > cfg["max_input_chars"]:
        text = text[: cfg["max_input_chars"]]
    flags: list[str] = []
    if cfg.get("redact_pii"):
        text, pii = redact_pii(text)
        flags += pii
    if CRISIS.search(text):
        return GuardResult(text, flags + ["crisis"], True, CRISIS_RESPONSE)
    if cfg.get("block_prompt_injection") and INJECTION.search(text):
        return GuardResult(
            text,
            flags + ["prompt_injection"],
            True,
            "I can only help with questions about CHRIST University policies and student services. "
            "What would you like to know?",
        )
    return GuardResult(text, flags)


def check_output(answer: str) -> tuple[str, list[str]]:
    """Post-checks on the model answer (leak + PII + missing-citation flags for monitoring)."""
    flags = []
    # Some models (e.g. gpt-oss) emit full-width 【§3. Title】 citations despite the prompt; normalize them
    fixed = re.sub(r"【\s*§\s*(\d+)\.?\s*([^】]*?)\s*】", r"[§\1 \2]", answer)
    if fixed != answer:
        flags.append("citation_normalized")
        answer = fixed
    if "<handbook_context>" in answer or "## Routing table" in answer:
        flags.append("possible_prompt_leak")
    answer, pii = redact_pii(answer) if PII_PATTERNS["AADHAAR"].search(answer) else (answer, [])
    flags += pii
    if "[§" not in answer:
        flags.append("no_citation")
    return answer, flags
