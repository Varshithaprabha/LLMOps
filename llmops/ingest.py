"""Data pipeline: load the student handbook (.md/.txt/.pdf), chunk it by section, build a BM25 index.

Run:  python -m llmops.ingest
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .config import load_config, path

STOPWORDS = set(
    "a an the and or of to in on for is are be by with as at from that this it its if not no can may "
    "must will shall should do does i you your my me we our they their what how when where which who "
    "whom why there any all each per than then so such about into within".split()
)


# Words whose short and long forms don't share a stem after suffix stripping
CANON = {"exam": "examin", "exams": "examin", "eligible": "eligibil", "eligibility": "eligibil"}


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if t in STOPWORDS or len(t) < 2 and not t.isdigit():
            continue
        # light stemming so "exams"/"examination", "required"/"requirement", "fees"/"fee" match
        t = CANON.get(t, t)
        for suf in ("ations", "ation", "ments", "ment", "ing", "ed", "es", "s"):
            if len(t) > 4 and t.endswith(suf):
                t = t[: -len(suf)]
                break
        if len(t) > 4 and t.endswith("e"):
            t = t[:-1]
        out.append(t)
    return out


def _read_file(p: Path) -> str:
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join((page.extract_text() or "") for page in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8")


_PAGE_NOISE = re.compile(r"^\s*(?:\d{1,3}\s*Handbook \d{4}-\d{2}|Handbook \d{4}-\d{2}\s*\d{1,3})\s*$", re.M)


def split_pdf_sections(text: str, source: str, max_words: int) -> list[dict]:
    """Split a PDF handbook on the chapters listed in its 'Table of Contents'.

    PDF text has no markdown headings, and numbered list items ("1. Download the form…") look
    like headings, so only TOC chapter titles are used, found in order after the TOC itself.
    Each chapter is then packed line-by-line into ~max_words chunks.
    """
    text = _PAGE_NOISE.sub("", text)
    toc_at = text.find("Table of Contents")
    if toc_at < 0:
        return []
    toc = []
    for line in text[toc_at:].splitlines()[1:]:
        m = re.match(r"^(\d{1,2})\.\s+(.+?)(?:\s+\d{1,3})?\s*$", line.strip())
        if m and int(m.group(1)) == len(toc) + 1:
            toc.append((m.group(1), m.group(2).strip()))
        elif toc and line.strip() and not line.strip().startswith("("):
            if not m:
                break
    if not toc:
        return []

    # Locate each chapter heading in order, after the TOC block
    pos, starts = toc_at + 200, []
    for num, title in toc:
        pat = re.compile(rf"^{num}\.\s+{re.escape(title[:25])}", re.M)
        m = pat.search(text, pos)
        if not m:
            continue
        starts.append((m.start(), m.end(), f"{num}. {title}"))
        pos = m.end()

    sections = []
    for i, (s, e, title) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        lines = [ln.strip() for ln in text[e:end].splitlines() if ln.strip()]
        part, cur, n = 0, [], 0
        for ln in lines:
            w = len(ln.split())
            if cur and n + w > max_words:
                part += 1
                sections.append({"section": title, "text": "\n".join(cur), "source": source, "part": part})
                cur, n = cur[-2:], sum(len(x.split()) for x in cur[-2:])  # 2-line overlap
            cur.append(ln)
            n += w
        if cur:
            part += 1
            sections.append({"section": title, "text": "\n".join(cur), "source": source, "part": part})
    return sections


def split_sections(text: str, source: str) -> list[dict]:
    """Split on markdown '## ' headings or numbered headings like '3. Attendance Policy'."""
    heading = re.compile(r"^(?:#{1,3}\s+(.+)|(\d{1,2}\.\s+[A-Z][^\n]{2,80}))\s*$", re.M)
    matches = list(heading.finditer(text))
    sections = []
    for i, m in enumerate(matches):
        title = (m.group(1) or m.group(2)).strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        if body:
            sections.append({"section": title, "text": body, "source": source})
    if not sections and text.strip():
        sections.append({"section": source, "text": text.strip(), "source": source})
    return sections


def chunk_section(sec: dict, max_words: int) -> list[dict]:
    """Keep a section whole if small; otherwise split on paragraphs/bullets up to max_words."""
    words = sec["text"].split()
    if len(words) <= max_words:
        return [sec]
    parts, cur = [], []
    for para in re.split(r"\n(?=- |\n)", sec["text"]):
        if cur and len(" ".join(cur + [para]).split()) > max_words:
            parts.append("\n".join(cur))
            cur = []
        cur.append(para.strip())
    if cur:
        parts.append("\n".join(cur))
    return [{**sec, "text": p, "part": i + 1} for i, p in enumerate(parts)]


def build_index() -> dict:
    cfg = load_config()
    rcfg = cfg["retrieval"]
    hdir = path(rcfg["handbook_dir"])
    files = sorted(p for p in hdir.iterdir() if p.suffix.lower() in {".md", ".txt", ".pdf"})
    if not files:
        raise SystemExit(f"No handbook files found in {hdir}")

    chunks, digest = [], hashlib.sha256()
    for f in files:
        raw = _read_file(f)
        digest.update(raw.encode("utf-8"))
        if f.suffix.lower() == ".pdf":
            pdf_secs = split_pdf_sections(raw, f.name, rcfg["chunk_max_words"])
            if pdf_secs:
                chunks.extend(pdf_secs)
                continue
        for sec in split_sections(raw, f.name):
            chunks.extend(chunk_section(sec, rcfg["chunk_max_words"]))

    df: Counter = Counter()
    for i, c in enumerate(chunks):
        c["id"] = f"c{i:03d}"
        # Section title is indexed too (boosted by repetition) so topic words match strongly
        c["tokens"] = tokenize((c["section"] + " ") * 2 + c["text"])
        df.update(set(c["tokens"]))

    n = len(chunks)
    index = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "data_version": digest.hexdigest()[:12],  # changes whenever the handbook changes
        "sources": [f.name for f in files],
        "n_chunks": n,
        "avgdl": sum(len(c["tokens"]) for c in chunks) / max(n, 1),
        "idf": {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()},
        "chunks": chunks,
    }
    out = path(rcfg["index_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index


if __name__ == "__main__":
    idx = build_index()
    print(f"Indexed {idx['n_chunks']} chunks from {idx['sources']} (data_version={idx['data_version']})")
