# CHRISTAssist: LLMOps for a CHRIST University Student Support Chatbot

CHRISTAssist answers student questions about CHRIST (Deemed to be University) policies, such as
attendance, exams, fees, scholarships, counselling, anti-ragging, hostel and certificates. It answers
**only from the Student Handbook**, cites the handbook section it used, and points the student to
the right office when the handbook doesn't have the answer.

The repository covers the whole LLMOps lifecycle: data pipeline, prompt engineering and versioning,
retrieval-augmented generation (RAG), guardrails, serving, evaluation with a CI quality gate, and
monitoring with a user-feedback loop.

## Architecture

```
            ┌──────────────────── DATA PIPELINE ────────────────────┐
 Handbook   │ ingest.py: load .md/.pdf → split by section → chunk   │
 (.md/.pdf) ─┤  → BM25 index (data/index) + data_version hash        │
            └───────────────────────────┬───────────────────────────┘
                                        │
 Student ─► FastAPI /chat ─► guardrails (PII redaction, injection block, crisis escalation)
   ▲                           │
   │                           ▼
   │                   retriever.py (top-k handbook sections; low score → "contact office")
   │                           │
   │                           ▼
   │        prompts.py: registry (v1, v2…) + handbook topic map → system prompt (cached)
   │                   + <handbook_context> + <student_question>
   │                           │
   │                           ▼
   │   llm.py: Groq (openai/gpt-oss-120b, default) | Claude (claude-opus-5-5)
   │           | MockLLM (offline / CI), chosen by llm.provider in config
   │                           │
   │                           ▼
   └──── answer + sources ◄── output checks (citation, leak, PII) ──► monitoring.py
                                                                     logs/interactions.jsonl
 👍/👎 ─► /feedback ─► logs/feedback.jsonl ─────────────────────────► /metrics dashboard

 CI/CD (.github/workflows): ingest → prompts → unit tests → eval gate (golden set) → Docker build
```

## LLMOps lifecycle mapping

| Stage | What is implemented | Where |
|---|---|---|
| Data management | Handbook ingestion (.md/.txt/.pdf), section chunking, content-hash `data_version` | `llmops/ingest.py` |
| Prompt engineering | Handbook-driven system prompt, citation rules, routing table, safety policy | `prompts/system_prompt_v2.md` |
| Prompt versioning | Registry with owner, status and changelog; SHA per prompt; canary/A-B routing | `prompts/registry.yaml`, `llmops/prompts.py` |
| Retrieval (RAG) | BM25 over handbook sections; confidence threshold leads to escalation | `llmops/retriever.py` |
| Model gateway | Pluggable providers: Groq (default) and Anthropic Claude, with one interface, error handling and an offline mock | `llmops/llm.py` |
| Guardrails | PII redaction (phone, email, Aadhaar, register no.), prompt-injection block, crisis response, output checks | `llmops/guardrails.py` |
| Serving | FastAPI `/chat`, `/feedback`, `/health`, `/metrics`, and a web chat UI | `llmops/app.py`, `ui/index.html` |
| Evaluation | Golden set (25 cases): retrieval hit rate, keyword coverage, guardrail accuracy, optional LLM-as-judge | `llmops/evaluate.py`, `eval/golden_set.jsonl` |
| CI/CD | Tests and an eval quality gate block the deploy, then a Docker image is built | `.github/workflows/llmops-ci.yml`, `Dockerfile` |
| Monitoring | Per-request logs: latency, tokens, cost, cache hits, prompt/data version, flags, sections | `llmops/monitoring.py` |
| Feedback loop | Thumbs up/down are logged. Thumbs-down answers are added to the golden set, then the prompt is improved and re-evaluated | `/feedback` |

## Quick start

```bash
pip install -r requirements.txt
```

```bash
python -m llmops.ingest
```

```bash
python -m llmops.prompts
```

```bash
uvicorn llmops.app:app --reload --port 8000
```

Then open http://localhost:8000. Put your Groq key (from https://console.groq.com/keys) in a `.env`
file as `GROQ_API_KEY=...` (see `.env.example`). Without a key, the app runs a free, offline
**MockLLM** that answers by quoting handbook text. To use Claude instead, set `llm.provider: anthropic`
in `config/config.yaml` and add `ANTHROPIC_API_KEY`.

Other commands:

```bash
python -m llmops.chatbot
```

```bash
python -m pytest -q
```

```bash
python -m llmops.evaluate
```

```bash
python -m llmops.evaluate --judge --prompt v2
```

```bash
python -m llmops.monitoring
```

## Using the official handbook

The bot answers from the official **CHRISTITE Handbook 2026-27** PDF,
`data/handbook/christ_student_handbook_2026-27.pdf`. For PDFs, `ingest.py` takes the chapters from
the handbook's Table of Contents (16 chapters, such as `9. Assessment and Promotion Policy`) and packs
each one into chunks of about 220 words. The earlier markdown knowledge-base edition is kept in
`data/archive/` and is not indexed.

For a new academic year, replace the PDF in `data/handbook/` and rerun `python -m llmops.ingest` and
`python -m llmops.prompts`. The `data_version` hash changes, and every log line and eval report records
which handbook version produced it. The golden set (`eval/golden_set.jsonl`) names handbook chapters
and figures, so re-check it against the new edition.

## Releasing a new prompt version

1. Add `prompts/system_prompt_v3.md` and register it in `prompts/registry.yaml`.
2. Run `python -m llmops.evaluate --prompt v3 --judge` and compare the result with v2.
3. Canary release: set `canary_version: v3` and `canary_percent: 10` in `config/config.yaml`.
4. Watch `/metrics` (`by_prompt_version`, thumbs-up rate, flags). Promote v3 to `active_version`, or roll back.
