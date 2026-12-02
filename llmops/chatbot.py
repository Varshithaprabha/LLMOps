"""Orchestrator: guardrails -> retrieval -> prompt -> LLM -> output checks -> logging."""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field

from . import guardrails, monitoring
from .config import load_config
from .llm import MockLLM, get_llm
from .prompts import build_user_message, choose_version, load_prompt
from .retriever import Retriever

LOW_CONFIDENCE_MSG = (
    "I couldn't find this in the CHRIST Student Handbook, so I don't want to guess. "
    "Please contact the **Office of Students' Welfare** or check the student portal, and they "
    "will direct you to the right office."
)
MAX_HISTORY_TURNS = 4


@dataclass
class ChatResponse:
    request_id: str
    answer: str
    sources: list[dict] = field(default_factory=list)
    prompt_version: str = ""
    model: str = ""
    flags: list[str] = field(default_factory=list)
    latency_ms: int = 0


class ChristAssist:
    def __init__(self) -> None:
        self.cfg = load_config()
        self.retriever = Retriever()
        self.llm = get_llm(self.cfg["llm"])
        self._prompts: dict = {}

    def _prompt(self, version: str):
        if version not in self._prompts:
            self._prompts[version] = load_prompt(version, self.retriever.section_titles())
        return self._prompts[version]

    def ask(self, question: str, session_id: str | None = None, history: list[dict] | None = None) -> ChatResponse:
        t0 = time.perf_counter()
        rid = uuid.uuid4().hex[:12]
        version = choose_version(session_id)
        prompt = self._prompt(version)
        g = guardrails.check_input(question, self.cfg["guardrails"])
        record = {
            "request_id": rid, "session_id": session_id, "prompt_version": version,
            "prompt_sha": prompt.sha, "data_version": self.retriever.data_version,
            "question": g.text,  # PII-redacted
        }

        if g.blocked:
            resp = ChatResponse(rid, g.canned_response, [], version, "guardrail", g.flags)
            return self._finish(resp, record, t0)

        chunks = self.retriever.search(g.text)
        low_conf = not chunks or chunks[0]["score"] < self.cfg["retrieval"]["min_score"]
        sources = [{"section": c["section"], "score": c["score"]} for c in chunks]
        record.update(sections=[c["section"] for c in chunks], low_confidence=low_conf)
        if low_conf:
            resp = ChatResponse(rid, LOW_CONFIDENCE_MSG, sources, version, "none", g.flags + ["low_confidence"])
            return self._finish(resp, record, t0)

        messages = list((history or [])[-2 * MAX_HISTORY_TURNS:])
        messages.append({"role": "user", "content": build_user_message(g.text, chunks)})
        result = self.llm.generate(prompt.text, messages)
        if result.error and result.error.startswith("rate_limited") and not isinstance(self.llm, MockLLM):
            # Every model is over quota: still answer, by quoting the matching handbook passages
            result = MockLLM().generate(prompt.text, messages)
            answer, flags = guardrails.check_output(result.text)
            flags.append("llm_fallback_extractive")
        elif result.error:
            answer, flags = (
                "Sorry, I'm having trouble answering right now. Please try again in a moment, or contact "
                "the Office of Students' Welfare.", ["llm_error"],
            )
        else:
            answer, flags = guardrails.check_output(result.text)
        record.update(
            model=result.model, input_tokens=result.input_tokens, output_tokens=result.output_tokens,
            cache_read_tokens=result.cache_read_tokens, stop_reason=result.stop_reason, error=result.error,
            cost_usd=monitoring.cost_usd(result.model, result.input_tokens, result.output_tokens),
        )
        resp = ChatResponse(rid, answer, sources, version, result.model, g.flags + flags)
        return self._finish(resp, record, t0)

    def _finish(self, resp: ChatResponse, record: dict, t0: float) -> ChatResponse:
        resp.latency_ms = int((time.perf_counter() - t0) * 1000)
        record.setdefault("model", resp.model)
        record.update(latency_ms=resp.latency_ms, flags=resp.flags, answer_chars=len(resp.answer))
        monitoring.log_interaction(record)
        return resp


if __name__ == "__main__":
    import sys

    # Windows consoles default to cp1252, which can't print the §, ‑ and narrow spaces models emit
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    bot = ChristAssist()
    print(f"CHRISTAssist ({type(bot.llm).__name__}, prompt {bot.cfg['prompt']['active_version']}). Ctrl+C to exit.")
    hist: list[dict] = []
    while True:
        try:
            q = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            break
        r = bot.ask(q, session_id="cli", history=hist)
        print(f"\nCHRISTAssist: {r.answer}\n  sources={[s['section'] for s in r.sources]} flags={r.flags}")
        hist += [{"role": "user", "content": q}, {"role": "assistant", "content": r.answer}]
