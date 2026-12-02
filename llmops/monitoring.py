"""Observability: structured interaction logs, cost tracking, user feedback, and a metrics summary.

Run:  python -m llmops.monitoring     -> prints the monitoring dashboard summary
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from datetime import datetime, timezone

from .config import load_config, path


def _append(p, record: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def cost_usd(model: str, in_tok: int, out_tok: int) -> float:
    prices = load_config()["monitoring"]["pricing"]
    p = prices.get(model) or next((v for k, v in prices.items() if model.startswith(k)), {"input": 0, "output": 0})
    return round(in_tok / 1e6 * p["input"] + out_tok / 1e6 * p["output"], 6)


def log_interaction(record: dict) -> None:
    record.setdefault("ts", datetime.now(timezone.utc).isoformat())
    _append(path(load_config()["monitoring"]["log_path"]), record)


def log_feedback(request_id: str, rating: int, comment: str = "") -> None:
    _append(
        path(load_config()["monitoring"]["feedback_path"]),
        {"ts": datetime.now(timezone.utc).isoformat(), "request_id": request_id, "rating": rating, "comment": comment[:500]},
    )


def _read(p) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def summary() -> dict:
    m = load_config()["monitoring"]
    logs, fb = _read(path(m["log_path"])), _read(path(m["feedback_path"]))
    if not logs:
        return {"requests": 0}
    lat = sorted(r["latency_ms"] for r in logs)
    flags = Counter(f for r in logs for f in r.get("flags", []))
    n = len(logs)
    return {
        "requests": n,
        "latency_p50_ms": statistics.median(lat),
        "latency_p95_ms": lat[min(n - 1, int(0.95 * n))],
        "error_rate": round(sum(1 for r in logs if r.get("error")) / n, 3),
        "fallback_to_office_rate": round(sum(1 for r in logs if r.get("low_confidence")) / n, 3),
        "total_cost_usd": round(sum(r.get("cost_usd", 0) for r in logs), 4),
        "avg_tokens_in": round(statistics.mean(r.get("input_tokens", 0) for r in logs)),
        "avg_tokens_out": round(statistics.mean(r.get("output_tokens", 0) for r in logs)),
        "cache_read_tokens": sum(r.get("cache_read_tokens", 0) for r in logs),
        "by_prompt_version": dict(Counter(r["prompt_version"] for r in logs)),
        "by_model": dict(Counter(r["model"] for r in logs)),
        "guardrail_flags": dict(flags),
        "top_sections": dict(Counter(s for r in logs for s in r.get("sections", [])[:1]).most_common(5)),
        "feedback_count": len(fb),
        "thumbs_up_rate": round(sum(1 for f in fb if f["rating"] > 0) / len(fb), 3) if fb else None,
    }


def negative_feedback_cases(limit: int = 20) -> list[dict]:
    """Join thumbs-down feedback with interaction logs for golden-set curation."""
    m = load_config()["monitoring"]
    fb = [f for f in _read(path(m["feedback_path"])) if f.get("rating", 0) < 0]
    if not fb:
        return []
    by_id = {r["request_id"]: r for r in _read(path(m["log_path"])) if "request_id" in r}
    cases = []
    for f in reversed(fb[-limit:]):
        rec = by_id.get(f["request_id"], {})
        cases.append({
            "ts": f.get("ts"),
            "request_id": f["request_id"],
            "question": rec.get("question", ""),
            "prompt_version": rec.get("prompt_version", ""),
            "model": rec.get("model", ""),
            "sections": rec.get("sections", []),
            "flags": rec.get("flags", []),
            "comment": f.get("comment", ""),
        })
    return cases


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--review", action="store_true", help="Print thumbs-down cases joined with interaction logs")
    args = ap.parse_args()
    print(json.dumps(negative_feedback_cases() if args.review else summary(), indent=2, ensure_ascii=False))
