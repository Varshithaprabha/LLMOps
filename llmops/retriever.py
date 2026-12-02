"""BM25 retriever over the handbook index (no external vector DB needed)."""
from __future__ import annotations

import json
from collections import Counter

from .config import load_config, path
from .ingest import build_index, tokenize

K1, B = 1.5, 0.75


class Retriever:
    def __init__(self) -> None:
        cfg = load_config()["retrieval"]
        p = path(cfg["index_path"])
        self.index = json.loads(p.read_text(encoding="utf-8")) if p.exists() else build_index()
        self.top_k = cfg["top_k"]
        self.min_score = cfg["min_score"]

    @property
    def data_version(self) -> str:
        return self.index["data_version"]

    def section_titles(self) -> list[str]:
        seen = []
        for c in self.index["chunks"]:
            if c["section"] not in seen:
                seen.append(c["section"])
        return seen

    def search(self, query: str, k: int | None = None) -> list[dict]:
        q = tokenize(query)
        idf, avgdl = self.index["idf"], self.index["avgdl"]
        scored = []
        for c in self.index["chunks"]:
            tf = Counter(c["tokens"])
            dl = len(c["tokens"])
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += idf.get(t, 0) * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / avgdl))
            if s > 0:
                scored.append((s, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"id": c["id"], "section": c["section"], "text": c["text"], "score": round(s, 3)}
            for s, c in scored[: k or self.top_k]
        ]
