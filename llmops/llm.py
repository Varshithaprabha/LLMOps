"""LLM gateway with pluggable providers.

- GroqLLM   : Groq Cloud (default, e.g. openai/gpt-oss-120b) via the `groq` SDK, key in GROQ_API_KEY
- ClaudeLLM : Anthropic Claude via the `anthropic` SDK, key in ANTHROPIC_API_KEY
- MockLLM   : offline extractive responder for CI / no-credential runs

Every provider exposes the same interface:
    .model, .generate(system, messages) -> LLMResult, .judge_json(system, user, schema) -> dict
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    stop_reason: str = "end_turn"
    error: str | None = None


# --------------------------------------------------------------------------- Groq
class GroqLLM:
    def __init__(self, cfg: dict) -> None:
        import groq

        self.groq = groq
        self.client = groq.Groq(max_retries=3, timeout=60.0)  # reads GROQ_API_KEY
        self.cfg = cfg
        self.model = cfg["model"]

    def _kwargs(self, model: str | None = None) -> dict:
        kw = {"model": model or self.model, "max_completion_tokens": self.cfg["max_tokens"]}
        if self.cfg.get("reasoning_effort"):  # supported by reasoning models such as gpt-oss
            kw.update(reasoning_effort=self.cfg["reasoning_effort"], include_reasoning=False)
        return kw

    def generate(self, system: str, messages: list[dict]) -> LLMResult:
        g = self.groq
        # Groq rate limits (incl. the free tier's tokens-per-day cap) are per model, so a
        # rate-limited request is retried on the next model in `fallback_models`.
        models = [self.model, *self.cfg.get("fallback_models", [])]
        for i, model in enumerate(models):
            try:
                resp = self.client.chat.completions.create(
                    messages=[{"role": "system", "content": system}, *messages], **self._kwargs(model)
                )
                break
            except g.RateLimitError as e:
                if i + 1 < len(models):
                    continue
                return LLMResult("", model, error=f"rate_limited: {e}")
            except g.APIStatusError as e:
                return LLMResult("", model, error=f"api_error_{e.status_code}: {e.message}")
            except g.APIConnectionError as e:
                return LLMResult("", model, error=f"connection_error: {e}")

        choice = resp.choices[0]
        usage = resp.usage
        details = getattr(usage, "prompt_tokens_details", None)
        return LLMResult(
            (choice.message.content or "").strip(),
            resp.model,
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
            (getattr(details, "cached_tokens", 0) or 0) if details else 0,
            choice.finish_reason or "stop",
        )

    def judge_json(self, system: str, user: str, schema: dict) -> dict:
        resp = self.client.chat.completions.create(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_schema", "json_schema": {"name": "grade", "strict": True, "schema": schema}},
            **{**self._kwargs(), "max_completion_tokens": 1024},
        )
        return json.loads(resp.choices[0].message.content or "{}")


# --------------------------------------------------------------------------- Claude
class ClaudeLLM:
    def __init__(self, cfg: dict) -> None:
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=3, timeout=60.0)
        self.cfg = cfg
        self.model = cfg["model"]

    def generate(self, system: str, messages: list[dict]) -> LLMResult:
        a, c = self.anthropic, self.cfg
        kwargs = dict(
            model=self.model,
            max_tokens=c["max_tokens"],
            # Stable system prompt is cached: identical on every request -> cheaper & faster
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            output_config={"effort": c.get("effort", "low")},
        )
        try:
            if c.get("use_fallbacks"):
                # Server-side refusal fallback: a declined request is retried on a fallback model
                resp = self.client.beta.messages.create(
                    **kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
                )
            else:
                resp = self.client.messages.create(**kwargs)
        except a.RateLimitError as e:
            return LLMResult("", self.model, error=f"rate_limited: {e}")
        except a.APIStatusError as e:
            return LLMResult("", self.model, error=f"api_error_{e.status_code}: {e.message}")
        except a.APIConnectionError as e:
            return LLMResult("", self.model, error=f"connection_error: {e}")

        if resp.stop_reason == "refusal":
            return LLMResult(
                "I'm not able to help with that request. For University matters, please contact the "
                "Office of Students' Welfare.",
                resp.model, resp.usage.input_tokens, resp.usage.output_tokens, stop_reason="refusal",
            )
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return LLMResult(
            text, resp.model, resp.usage.input_tokens, resp.usage.output_tokens,
            getattr(resp.usage, "cache_read_input_tokens", 0) or 0, resp.stop_reason,
        )

    def judge_json(self, system: str, user: str, schema: dict) -> dict:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return json.loads(next(b.text for b in resp.content if b.type == "text"))


# --------------------------------------------------------------------------- Mock
class MockLLM:
    """Deterministic extractive responder: returns the best-matching handbook sentences with citations.

    Lets the whole pipeline (API, eval, CI) run offline without credentials or cost.
    """

    model = "mock"

    def generate(self, system: str, messages: list[dict]) -> LLMResult:
        from .ingest import tokenize

        user = messages[-1]["content"]
        q = re.search(r"<student_question>\n(.*?)\n</student_question>", user, re.S).group(1)
        qtok = set(tokenize(q))
        excerpts = re.findall(r'<excerpt section="(.*?)">\n(.*?)\n</excerpt>', user, re.S)
        if not excerpts:
            return LLMResult(
                "I couldn't find this in the student handbook. Please contact the Office of Students' "
                "Welfare or check the student portal for help.",
                self.model,
            )
        scored = []
        for rank, (sec, body) in enumerate(excerpts[:2]):
            unwrapped = re.sub(r"\n(?!- )", " ", body)  # re-join hard-wrapped bullet lines
            for line in unwrapped.split("\n"):
                line = re.sub(r"\s+", " ", line.strip("- ").strip())
                if len(line) < 25:
                    continue
                overlap = len(qtok & set(tokenize(line)))
                if overlap:
                    scored.append((overlap - rank * 0.5, line, sec))
        scored.sort(key=lambda x: -x[0])
        top = scored[:4] or [(0, excerpts[0][1].split("\n")[0].strip("- "), excerpts[0][0])]
        sec_num = lambda s: s.split(".", 1)[0] if s[:1].isdigit() else "?"
        bullets = "\n".join(
            f"- {line} [§{sec_num(sec)} {sec.split('. ', 1)[-1]}]" for _, line, sec in top
        )
        text = f"Here is what the CHRIST Student Handbook says:\n{bullets}"
        return LLMResult(text, self.model, len(user) // 4, len(text) // 4)

    def judge_json(self, system: str, user: str, schema: dict) -> dict:
        raise RuntimeError("LLM judge needs a real provider (set GROQ_API_KEY or ANTHROPIC_API_KEY).")


# --------------------------------------------------------------------------- factory
PROVIDERS = {
    "groq": (GroqLLM, ("GROQ_API_KEY",)),
    "anthropic": (ClaudeLLM, ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")),
}


def provider_config(cfg: dict) -> tuple[str, dict]:
    """Merge shared llm settings with the active provider's block."""
    name = cfg["provider"]
    return name, {"max_tokens": cfg["max_tokens"], **cfg[name]}


def get_llm(cfg: dict):
    name, pcfg = provider_config(cfg)
    cls, key_vars = PROVIDERS[name]
    has_key = any(os.environ.get(k) for k in key_vars)
    if os.environ.get("LLMOPS_MOCK") == "1" or (cfg.get("mock_when_no_key") and not has_key):
        return MockLLM()
    return cls(pcfg)
