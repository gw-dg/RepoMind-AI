# RepoMind AI

**AI-powered codebase analysis agent for deep repository understanding.**

RepoMind parses repositories into Tree-sitter AST chunks, constructs file dependency graphs, builds hybrid dense + lexical vector indexes in Qdrant, and runs a read-only LangGraph agent that streams cited, multi-file explanations to a React/TypeScript UI.

![RepoMind Demo](demo.gif)

## Key Capabilities

- **AST-Aware Chunking**: Uses Tree-sitter queries across 18 core AST-queried languages (plus structured documentation/config chunking for Markdown/YAML/HTML and documented line fallback for Scala, Swift, Bash, JSON, TOML, `Dockerfile`, and `Makefile`).
- **Hybrid Qdrant Search (Dense + BM25 RRF)**: Combines `qwen3-embedding:0.6b` dense semantic vectors with code-aware sparse BM25-IDF vectors (`Prefetch` + intent-weighted `RrfQuery`) and metadata ranking (symbol/file-path boosts and active-vs-legacy code status).
- **8-Tool LangGraph Agent**: Performs multi-step exploration across code, file chunks (with optional line-range slicing), dependency graphs, and BFS import paths (`trace_path`), with per-run canonical caching for read-only tools and live SSE event streaming.
- **Security & Isolation**:
  - HTTPS + allowlisted-host Git cloning with private/loopback IP SSRF blocking, option-injection guards, temporary staging dirs, and collision-resistant `owner__repo-<hash>` IDs.
  - Centralized file filtering, binary detection, and secret pattern scanning/redaction across ingestion, dependency graphs, repo summaries, and `/treelist` / `/file` endpoints.
  - Pre-SSE UUID and cross-repository session ownership enforcement (`400`/`403`/`404`/`503`), intent-aware guardrails (allowing security/migration code questions while blocking prompt injections and imperative execution), and `<untrusted_repo_data>` delimiter escaping.
- **Auditable Evaluation & Test Suites**: Includes a 22-query retrieval + agent benchmark (`evals/`) with deterministic file/line/AST-symbol citation checks, claim-level faithfulness via an independent LLM judge, plus 84 backend unit/API/PostgreSQL integration tests and frontend contract tests.

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                       Frontend (React + Vite)                        │
│  ┌───────────┐ ┌──────────────┐ ┌───────────┐ ┌──────────────────┐   │
│  │ Sessions  │ │ File Explorer│ │   Chat    │ │  Context Panel   │   │
│  │ Sidebar   │ │ + Tree View  │ │  (SSE)    │ │  Monaco Editor   │   │
│  └───────────┘ └──────────────┘ └───────────┘ └──────────────────┘   │
└─────────────────────────────┬────────────────────────────────────────┘
                              │ HTTP / SSE
┌─────────────────────────────▼────────────────────────────────────────┐
│                        FastAPI Backend                               │
│                                                                      │
│  ┌──────────────┐  ┌──────────┐  ┌───────────┐  ┌─────────────────┐  │
│  │ Repo         │  │ Chunker  │  │ Indexer   │  │ Agent           │  │
│  │ Extractor    │→ │ (AST)    │→ │ Dense +   │→ │ (LangGraph)     │  │
│  │ Safe Clone + │  │ Tree-    │  │ Sparse    │  │ 8 Read-Only     │  │
│  │ Secret Scan  │  │ sitter   │  │ BM25      │  │ Tools + Cache   │  │
│  └──────────────┘  └──────────┘  └───────────┘  └─────────────────┘  │
│  ┌──────────────┐  ┌──────────┐  ┌───────────┐  ┌─────────────────┐  │
│  │ Graph        │  │ Summary  │  │ Hybrid    │  │ Legacy RAG      │  │
│  │ Builder      │  │ Generator│  │ Retriever │  │ (app/rag,       │  │
│  │ BFS/Imports  │  │ LLM-based│  │ RRF+Meta  │  │  unmounted)     │  │
│  └──────────────┘  └──────────┘  └───────────┘  └─────────────────┘  │
└───────────┬──────────────┬───────────────┬───────────────────────────┘
            │              │               │
     ┌──────▼──────┐ ┌─────▼─────┐  ┌──────▼──────┐
     │ PostgreSQL  │ │  Qdrant   │  │   Ollama    │
     │ Sessions &  │ │ Dense +   │  │  Embeddings │
     │ Messages    │ │ BM25 RRF  │  │  (Local)    │
     └─────────────┘ └───────────┘  └─────────────┘
```

## Tech Stack

### Backend & Evaluation
| Component | Technology |
|-----------|-----------|
| API Framework | FastAPI with SSE (`EventSourceResponse`) |
| AST Parsing | `tree-sitter` (18 AST-queried languages + fallback/doc/config chunkers) |
| Agent Framework | LangGraph state machine (`think_node` / `act_node`, per-run tool cache) |
| LLM Orchestration | LiteLLM (`rate_limited_completion` with RPM/TPM pacing & fallback, e.g. Gemini 2.5 Flash + Groq) |
| Embeddings | Ollama (`qwen3-embedding:0.6b`, 1024-d local) |
| Vector Database | Qdrant (named `dense` + `sparse` IDF vectors, `RrfQuery`, collection aliases) |
| Relational Database | PostgreSQL 17 + SQLAlchemy (`Session`, `Message` with UUID & JSONB `tool_calls`) |
| Evals & Testing | `unittest`, FastAPI `TestClient`, deterministic grounding + claim-level LLM judge (`evals/`) |

### Frontend
| Component | Technology |
|-----------|-----------|
| Framework | React 18 + TypeScript + Vite |
| Styling | Tailwind CSS v4 + shadcn/ui |
| Code Viewer | Monaco Editor (read-only) |
| State & Routing | TanStack Query v5 + React Router v7 |
| Markdown | `react-markdown` + `remark-gfm` + `rehype-highlight` |
| UI Utilities | `lucide-react`, `devicons-react`, `cmdk`, `sonner` |

## Supported Languages

- **AST-queried**: Python, JavaScript, TypeScript, TSX, Java, Go, Rust, C, C++, C#, Ruby, PHP, Kotlin, SQL, CSS, HTML, YAML, Markdown
- **Line-fallback / Config**: Scala, Swift, Bash, JSON/JSONC/JSON5, TOML, `Dockerfile`, `Makefile`

## Project Structure

```
RepoMind-AI/
├── app/
│   ├── main.py                      # FastAPI entry point + lifespan (DB init + Qdrant shutdown)
│   ├── pipeline.py                  # Orchestrates extraction, revision/status tagging & chunking
│   ├── repo_extractor/              # Safe cloning, centralized filtering & secret scanning
│   ├── chunker/                     # Tree-sitter AST & doc/config chunk builder + queries/
│   ├── indexer/                     # Embedder, sparse BM25 vectors, shared Qdrant store, migration
│   ├── retriever/                   # Hybrid dense + sparse RRF retriever + metadata ranking
│   ├── graph/                       # AST import parser (Py/JS/TS/etc.) & BFS traversal
│   ├── summarizer/                  # Repo and lazy-cached file summaries
│   ├── agent/                       # LangGraph agent, read-only tools, guardrails & prompts
│   ├── rag/                         # Legacy single-shot RAG implementation (unmounted)
│   ├── api/                         # /api/v1 REST & SSE endpoints + schemas
│   ├── db/                          # PostgreSQL SQLAlchemy engine, models & session CRUD
│   └── config/                      # Settings + rate-limited LiteLLM completion wrapper
├── evals/
│   ├── dataset.json                 # 22-question regression + held-out benchmark
│   ├── metrics.py                   # IR metrics, deterministic citations, tool stats & claim judge
│   ├── run_eval.py                  # End-to-end chunker, retrieval & agent evaluation runner
│   └── setup_eval_repo.py           # Helper to index target repo cleanly
├── frontend/
│   ├── favicon/                     # Optimized SVG + PNG/ICO app icons
│   ├── src/app/                     # 4-panel workspace UI, SSE client & shadcn/ui components
│   └── tests/api.test.ts            # Frontend API client & SSE parser unit tests
├── tests/                           # 84 Python unit, API, security & Postgres integration tests
├── docker-compose.yml               # Qdrant + PostgreSQL (5432/5433) + Ollama services
├── pyproject.toml                   # Python dependencies & metadata
└── .env                             # Local API keys & config (gitignored)
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/repo` | Validate GitHub URL & start background indexing pipeline |
| `GET` | `/api/v1/status/{repo_id}` | Poll indexing status, batch progress, and ETA |
| `POST` | `/api/v1/cancel/{repo_id}` | Cancel an active job and clean up artifacts |
| `GET` | `/api/v1/repos` | List indexed Qdrant collections |
| `POST` | `/api/v1/chat` | Pre-SSE session validation + streaming agent responses |
| `GET` | `/api/v1/treelist/{repo_id}` | Filtered file tree (excludes secrets/binaries/ignored dirs) |
| `GET` | `/api/v1/graph/{repo_id}` | Dependency graph nodes and edges |
| `GET` | `/api/v1/file/{repo_id}/{path}` | Safe file content + dependencies (`403` on sensitive files) |
| `GET` | `/api/v1/summary/{repo_id}/file` | Lazy-cached AI file summary |
| `GET` | `/api/v1/sessions/{repo_id}` | List chat sessions for a repo |
| `GET` | `/api/v1/sessions/{repo_id}/{id}` | Load session messages (ownership verified) |
| `DELETE` | `/api/v1/sessions/{repo_id}/{id}` | Delete chat session (ownership verified) |

## Agent Tools

All agent tools are strictly read-only:

| Tool | Description |
|------|-------------|
| `search_code(query)` | Hybrid dense + BM25 RRF code search with metadata ranking |
| `search_by_type(element_type, query)` | Filter chunks by `function`, `class`, `import`, `variable`, or `file_overview` |
| `get_repo_summary()` | Full architecture overview and file summaries |
| `get_file_summary(file_path)` | Summary and dependencies for a specific file |
| `get_file_chunks(file_path, start_line?, end_line?)` | Paginated file chunks via Qdrant scroll, optionally sliced by line range |
| `list_files()` | Sorted repository file manifest |
| `get_dependencies(file_path)` | Outgoing imports and reverse dependents for a file |
| `trace_path(source, target)` | Shortest import path via BFS |

## Getting Started

### Prerequisites

- Python 3.12+ (with `uv` or `.venv`)
- Node.js 22+ with `pnpm`
- Docker & Docker Compose

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/gw-dg/RepoMind-AI.git
cd RepoMind-AI

# 2. Start Qdrant, PostgreSQL (ports 5432 & 5433), and Ollama
docker compose up -d

# 3. Pull the local embedding model inside the Ollama container
docker compose exec ollama ollama pull qwen3-embedding:0.6b

# 4. Install Python dependencies
uv sync
```

Create a local `.env` file (never commit `.env` — it is ignored by `.gitignore`):

```dotenv
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
LLM_MODEL=gemini/gemini-2.5-flash
LLM_FALLBACK_MODEL=groq/openai/gpt-oss-120b
LLM_RATE_LIMIT=8
EMBEDDING_MODEL=ollama/qwen3-embedding:0.6b
EMBEDDING_DIMENSIONS=1024
EMBEDDING_BATCH_SIZE=10
OLLAMA_API_BASE=http://localhost:11434
QDRANT_URL=http://localhost:6333
DATABASE_URL=postgresql://repomind:repomind@localhost:5433/repomind
```

Run the backend and frontend:

```bash
# Terminal 1 — Backend API
uv run uvicorn app.main:app --port 8000

# Terminal 2 — Frontend UI
cd frontend
pnpm install
pnpm dev
```

Open `http://localhost:5173` and click `+` to index a public GitHub repository.

## Testing & Evaluations

```bash
# Backend unit, security, chunker, eval & API tests (84 tests)
.venv\Scripts\python.exe -m unittest discover -s tests -v

# Real PostgreSQL + FastAPI SSE integration test (requires Docker Postgres)
.venv\Scripts\python.exe -m unittest tests.test_phase1_integration -v

# Frontend typecheck, API/SSE tests & production build
cd frontend
pnpm exec tsc --noEmit
node --experimental-strip-types --test tests/api.test.ts
pnpm run build

# Run retrieval or full agent + independent-judge benchmarks
.venv\Scripts\python.exe -m evals.run_eval --repo-id RepoMind-AI_v2 --mode retrieval --retrieval-mode hybrid --suite all
.venv\Scripts\python.exe -m evals.run_eval --repo-id RepoMind-AI_v2 --mode agent --retrieval-mode hybrid --suite all
```

### Measured Benchmark Highlights
- **Retrieval (`n=19` answerable queries, top-5)**: Upgrading from baseline `RepoMind-AI` to `RepoMind-AI_v2` lifted `file_precision@5` from `0.4105` to `0.4947` (`v2_dense`) and raised exact `symbol_mrr` from `0.3800` to `0.5389` (`v2_hybrid`, reaching `0.8667` MRR / `1.00` hit@5 on held-out extended queries) at ~164ms median retrieval latency.
- **Agent & Auditable Evals (`n=22` queries, independent judge `groq/openai/gpt-oss-120b`)**: Achieved `0.9659` tool precision, `0.0091` duplicate tool call rate, `0.9048` file citation grounding (`1.0` valid line ranges & symbols, `0.0` invalid citations), and `1.00` unanswerable-query rejection (`3/3`, up from `0.50` baseline), with `0.7765` strict claim-level faithfulness across the 16 judge calls within Groq's 8k TPM request cap (`0.8081` correctness).

## Future Enhancements

- **Distributed workers (Celery + Redis)**: Offload cloning, AST parsing, embedding, and checkpointed indexing recovery from in-process background threads.
- **Differential reindexing**: Hash file contents and reuse unchanged chunk embeddings automatically across commits.
- **Token-level streaming & auth**: Stream LLM tokens incrementally and add user authentication / per-tenant repo isolation.
- **Visual dependency explorer**: Interactive graph canvas in the UI and multi-repository search.

## License

MIT
