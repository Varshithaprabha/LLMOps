"""Serving layer: FastAPI app with chat, feedback, health and metrics endpoints + a web chat UI.

Run:  uvicorn llmops.app:app --reload --port 8000
"""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import monitoring
from .chatbot import ChristAssist
from .config import ROOT, path

app = FastAPI(title="CHRISTAssist – Student Support Chatbot", version="1.0.0")
bot = ChristAssist()


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    history: list[Turn] = []


class FeedbackIn(BaseModel):
    request_id: str
    rating: Literal[-1, 1]  # +1 thumbs up, -1 thumbs down
    comment: str = ""


@app.get("/")
def ui():
    return FileResponse(ROOT / "ui" / "index.html")


@app.post("/chat")
def chat(body: ChatIn):
    return asdict(bot.ask(body.question, body.session_id, [t.model_dump() for t in body.history]))


@app.post("/feedback")
def feedback(body: FeedbackIn):
    monitoring.log_feedback(body.request_id, body.rating, body.comment)
    return {"ok": True}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm": type(bot.llm).__name__,
        "provider": bot.cfg["llm"]["provider"],
        "model": bot.llm.model,
        "prompt_version": bot.cfg["prompt"]["active_version"],
        "data_version": bot.retriever.data_version,
    }


@app.get("/metrics")
def metrics():
    return monitoring.summary()


@app.get("/feedback/review")
def feedback_review(limit: int = 20):
    return {"cases": monitoring.negative_feedback_cases(limit=max(1, min(limit, 100)))}


def _read_report_summary(rel_path: str, keys: tuple[str, ...]) -> dict | None:
    p = path(rel_path)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return {k: data[k] for k in keys if k in data}


@app.get("/eval")
def evaluation():
    latest = _read_report_summary(
        bot.cfg["evaluation"]["report_path"],
        ("ts", "prompt_version", "provider", "model", "llm_backend", "data_version", "metrics", "thresholds", "passed", "failed"),
    )
    compare = _read_report_summary(
        "eval/reports/compare.json",
        ("ts", "provider", "model", "llm_backend", "data_version", "prompt_version", "n_questions", "summary"),
    )
    return {"latest": latest, "compare": compare}
