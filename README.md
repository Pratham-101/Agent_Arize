# Indian Banking & Insurance AI Agent

Production-style demo: **FastAPI + LangGraph** agent with **RAG (Chroma)**, **tool calling**, **post-response evaluators**, **Arize AX tracing**, and a **React (Vite) + Tailwind** chat widget.

## Security warning

**Never commit API keys or paste them into public chats.** If any credential was shared in a message, **revoke and rotate** it in the OpenAI and Arize consoles before continuing. This repository only ships `backend/.env.example`; create `backend/.env` locally (it is gitignored).

## Architecture

| Layer | Technology |
| --- | --- |
| API | FastAPI (`POST /chat`, `POST /chat/stream`, `POST /feedback`, `GET /health`) |
| Agent | LangGraph `create_react_agent` + thread memory (`MemorySaver`) |
| LLM | OpenAI (`OPENAI_CHAT_MODEL`, default `gpt-4o-mini`) |
| RAG | Chroma persistent store + OpenAI embeddings |
| Observability | `arize-otel` `register()` + OpenInference OpenAI/LangChain instrumentors |
| Evaluations | Python pipeline: LLM judge, lexical groundedness, frustration, toxicity heuristics, tool-use check, custom rules |

Static JSON under `backend/data/knowledge/` is upserted into Chroma at startup for hybrid retrieval.

## Prerequisites

- Python 3.9+ (3.11+ recommended)
- Node 20+ (for the Vite UI; `npm` must be on your `PATH`)
- OpenAI API key
- Arize **Space ID** and **API key** (optional but recommended for tracing)

## Backend setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env: OPENAI_API_KEY, ARIZE_API_KEY, ARIZE_SPACE_ID
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Environment variables

| Variable | Description |
| --- | --- |
| `OPENAI_API_KEY` | Required |
| `ARIZE_API_KEY` | Arize AX API key |
| `ARIZE_SPACE_ID` | Space ID from Arize (often base64-like) |
| `ARIZE_PROJECT_NAME` | Project name in Arize (default `indian-finance-agent`) |
| `OPENAI_CHAT_MODEL` | Default `gpt-4o-mini` |
| `OPENAI_EMBEDDING_MODEL` | Default `text-embedding-3-small` |
| `BACKEND_CORS_ORIGINS` | Comma-separated origins (default `http://localhost:5173`) |

## Frontend setup

```bash
cd frontend
npm install
npm run dev
```

With the default Vite proxy, the UI calls `/chat` on the same origin (`5173`), which forwards to `http://127.0.0.1:8000`. For a hosted API, set `VITE_API_BASE` and rebuild.

## How Arize integration works

1. On startup, `observability/arize_setup.py` calls `arize.otel.register(space_id=..., api_key=..., project_name=...)`, which configures an **OpenTelemetry** `TracerProvider` exporting to **Arize AX** ([Arize AX tracing](https://docs.arize.com/arize/observe/tracing)).
2. `OpenAIInstrumentor` and `LangChainInstrumentor` attach to that provider so **chat completions**, **tool calls**, and **LangChain / LangGraph** spans follow **OpenInference** conventions.
3. **`using_attributes(session_id=…)`** (`observability/enriched_tracing.py`) wraps each `/chat` turn so **every nested span inherits `session.id`** — this is what makes **Sessions** in Arize group multi-turn traffic instead of looking empty.
4. **Root trace span** `indian_finance.chat_turn` sets OpenInference **`input.value` / `output.value`**, `openinference.span.kind=CHAIN`, **`graph.node.id`** / `graph.node.name`, and aggregate metrics (latency, tool names, token totals when available) so **Traces** and **Input/Output** panels populate for demos.
5. **`langgraph.react_agent.invoke`** (`agents/graph.py`) adds an explicit **AGENT** span with graph parentage under the API root so **Agent Graph / Agent Path** views show a clearer orchestration layer above LangGraph’s internal spans.
6. **RAG** (`rag/store.py`) emits **RETRIEVER** spans with `retrieval.documents` summaries whenever Chroma search runs (e.g. via `faq_retrieval`).
7. **Evaluations** (`evaluators/pipeline.py`) emit a suite of **`EVALUATOR`** spans (LLM judge, groundedness, safety/frustration, tool routing) with JSON outputs and scores so the **Evaluations** lane and span tables look active for stakeholder reviews.

Open the Arize project matching `ARIZE_PROJECT_NAME` to inspect traces, sessions, agent graph, latency, cost, and evaluator spans. For a richer demo, run several varied queries under the **same `session_id`** from the API or UI.

## API contract

`POST /chat`

```json
{ "message": "Difference between NEFT and RTGS?", "session_id": "optional-uuid" }
```

Response:

```json
{
  "response": "...",
  "metadata": {
    "latency_ms": 4200,
    "thread_id": "...",
    "tool_calls": [...],
    "retrieved_document_excerpts": ["..."],
    "token_usage": { "input_tokens": 0, "output_tokens": 0, "total_tokens": 0 },
    "evaluation": { ... }
  }
}
```

`POST /chat/stream` returns **SSE** (`text/event-stream`) with JSON lines from `graph.astream_events` for progressive UI integration.

## Tests

```bash
cd backend
source .venv/bin/activate
pytest tests/test_evaluators.py -q
```

## Sample evaluation output

See `docs/sample_evaluation_output.json` for a representative `metadata.evaluation` object. Live values depend on the question, retrieval hits, and the judge LLM output.

## Sample prompts (also in UI)

- “Best health insurance in India?”
- “Difference between NEFT and RTGS?”
- “How does term insurance work?”

## Project layout

```
indian-finance-agent/
  backend/
    agents/          # LangGraph agent + system prompt
    tools/           # Domain + calculator tools
    rag/             # Chroma index
    evaluators/      # Post-response evaluation pipeline
    observability/   # Arize / OTel bootstrap
    data/knowledge/  # Curated JSON knowledge
    main.py
  frontend/
    src/components/ChatWidget.tsx
    src/pages/Home.tsx
  docs/
```

## Limitations

- Curated KB is **small** and **not** a substitute for live RBI/IRDAI circular feeds.
- Evaluators are **heuristic + LLM-judge** samples; wire thresholds and batch jobs to your MLOps practice.
- In-memory session analytics reset on process restart.
