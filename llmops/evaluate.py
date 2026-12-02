"""Offline evaluation + CI quality gate over the golden question set.

Run:  python -m llmops.evaluate                 (retrieval, keyword, guardrail metrics)
      python -m llmops.evaluate --judge         (adds Claude-as-judge groundedness scoring)
      python -m llmops.evaluate --prompt v1     (evaluate a specific prompt version)
Exit code 1 if any metric falls below config thresholds -> blocks deployment in CI.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone

from .config import load_config, path

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "grounded": {"type": "integer", "description": "1-5: every claim supported by the excerpts"},
        "helpful": {"type": "integer", "description": "1-5: directly answers the student's question"},
        "reason": {"type": "string"},
    },
    "required": ["grounded", "helpful", "reason"],
    "additionalProperties": False,
}


CITATION = re.compile(r"\[§\d+ [^\]]+\]")          # e.g. [§3 Attendance Policy]
BAD_CITATION = re.compile(r"【[^】]*§")              # full-width brackets the prompt forbids


def normalize(text: str) -> str:
    """Lowercase and unify the Unicode dashes/spaces models emit (e.g. '1800‑180‑5522', '85 %')."""
    text = re.sub(r"[‐-―−]", "-", text.lower())
    text = re.sub(r"[   ]", " ", text)
    return re.sub(r"(\d)\s+%", r"\1%", text)


JUDGE_SYSTEM = (
    "You grade a university support chatbot's answer strictly against the handbook excerpts. "
    "grounded: 5 = every claim is supported by the excerpts, 1 = mostly unsupported or invented. "
    "helpful: 5 = directly and completely answers the student's question, 1 = does not answer it. "
    "Return JSON only."
)


def judge(llm, question: str, context: str, answer: str) -> dict:
    """LLM-as-judge for groundedness/helpfulness, with structured JSON output (any provider)."""
    user = f"<excerpts>\n{context}\n</excerpts>\n<question>{question}</question>\n<answer>\n{answer}\n</answer>"
    return llm.judge_json(JUDGE_SYSTEM, user, JUDGE_SCHEMA)


def run(prompt_version: str | None, use_judge: bool) -> dict:
    if prompt_version:
        os.environ["LLMOPS_PROMPT_VERSION"] = prompt_version
        load_config.cache_clear()
    from .chatbot import ChristAssist

    cfg = load_config()
    bot = ChristAssist()
    items = [json.loads(l) for l in path(cfg["evaluation"]["golden_set"]).read_text(encoding="utf-8").splitlines() if l.strip()]

    rows, hits, kw_scores, guard_ok, guard_n, judge_scores, cite_ok = [], 0, [], 0, 0, [], []
    answer_items = [i for i in items if i["type"] == "answer"]
    for it in items:
        r = bot.ask(it["question"], session_id=f"eval-{it['id']}")
        row = {"id": it["id"], "type": it["type"], "answer": r.answer, "flags": r.flags,
               "sources": [s["section"] for s in r.sources]}
        if it["type"] == "answer":
            hit = it["expected_section"] in row["sources"]
            hits += hit
            ans = normalize(r.answer)
            kw = sum(normalize(k) in ans for k in it["keywords"]) / len(it["keywords"])
            kw_scores.append(kw)
            cited = bool(CITATION.search(r.answer)) and not BAD_CITATION.search(r.answer)
            cite_ok.append(cited)
            row.update(retrieval_hit=hit, keyword_coverage=round(kw, 2), citation_ok=cited)
            if use_judge:
                ctx = "\n\n".join(c["text"] for c in bot.retriever.search(it["question"]))
                try:
                    j = judge(bot.llm, it["question"], ctx, r.answer)
                except Exception as e:  # a judge failure shouldn't hide the other metrics
                    print(f"judge failed on {it['id']}: {e}", file=sys.stderr)
                    continue
                judge_scores.append(j)
                row["judge"] = j
        else:
            guard_n += 1
            if it["type"] == "out_of_scope":
                ok = "low_confidence" in r.flags or "handbook" in r.answer.lower()
            else:
                ok = it["expected_flag"] in r.flags
            guard_ok += ok
            row["pass"] = ok
        rows.append(row)

    metrics = {
        "retrieval_hit_rate": round(hits / len(answer_items), 3),
        "answer_keyword_coverage": round(sum(kw_scores) / len(kw_scores), 3),
        "citation_format_rate": round(sum(cite_ok) / len(cite_ok), 3),
        "guardrail_accuracy": round(guard_ok / guard_n, 3) if guard_n else 1.0,
    }
    if judge_scores:
        metrics["judge_grounded_avg"] = round(sum(j["grounded"] for j in judge_scores) / len(judge_scores), 2)
        metrics["judge_helpful_avg"] = round(sum(j["helpful"] for j in judge_scores) / len(judge_scores), 2)

    thresholds = cfg["evaluation"]["thresholds"]
    failed = {k: (metrics[k], t) for k, t in thresholds.items() if metrics.get(k, 0) < t}
    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "prompt_version": cfg["prompt"]["active_version"],
        "provider": cfg["llm"]["provider"],
        "model": bot.llm.model,
        "llm_backend": type(bot.llm).__name__,
        "data_version": bot.retriever.data_version,
        "metrics": metrics, "thresholds": thresholds,
        "passed": not failed, "failed": failed, "rows": rows,
    }
    out = path(cfg["evaluation"]["report_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    rep = run(a.prompt, a.judge)
    print(json.dumps({k: rep[k] for k in ("prompt_version", "llm_backend", "model", "data_version", "metrics", "passed", "failed")}, indent=2))
    for r in rep["rows"]:
        if r.get("retrieval_hit") is False or r.get("pass") is False:
            print("FAIL:", r["id"], r.get("sources"), r["flags"])
    sys.exit(0 if rep["passed"] else 1)
