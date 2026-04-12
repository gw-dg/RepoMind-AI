# RepoMind AI

**AI-powered agent for deep code understanding across repositories.**

RepoMind goes beyond surface-level code reading. It parses repositories into AST-based semantic chunks, builds dependency graphs, generates AI summaries, and provides an agentic RAG system that can reason across files to answer complex questions about any codebase.

<video src="demo.mp4" autoplay loop muted playsinline width="100%"></video>

## What Makes It Different

When you paste a GitHub repo into ChatGPT or Claude, they read raw file content and give you a top-level overview. RepoMind:

- **Parses code into AST** using tree-sitter, creating semantically meaningful chunks (functions, classes, imports — not arbitrary text splits)
- **Builds a dependency graph** from import statements, understanding how files connect
- **Uses an AI agent with 8 tools** that can search code, trace import chains, read file summaries, and reason across multiple files before answering
- **Supports 18 programming languages** with language-specific query patterns

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          Frontend (React)                           │
│  ┌──────────┐ ┌──────────────┐ ┌───────────┐ ┌──────────────────┐  │
│  │ Sessions  │ │ File Explorer│ │   Chat    │ │  Context Panel   │  │
│  │ Sidebar   │ │ + Tree View  │ │  (SSE)    │ │  Monaco Editor   │  │
│  └──────────┘ └──────────────┘ └───────────┘ └──────────────────┘  │
└────────────────────────────┬────────────────────────────────────────┘
                             │ HTTP / SSE
┌────────────────────────────▼────────────────────────────────────────┐
│                       FastAPI Backend                                │
│                                                                      │
│  ┌─────────────┐  ┌──────────┐  ┌───────────┐  ┌────────────────┐  │
│  │ Repo        │  │ Chunker  │  │ Indexer   │  │ Agent          │  │
│  │ Extractor   │→ │ (AST)    │→ │ (Embed)   │→ │ (LangGraph)    │  │
│  │ Clone+Filter│  │ 18 langs │  │ Ollama/   │  │ 8 tools        │  │
│  └─────────────┘  └──────────┘  │ Gemini    │  │ Function Call   │  │
│                                  └───────────┘  └────────────────┘  │
│  ┌─────────────┐  ┌──────────┐  ┌───────────┐  ┌────────────────┐  │
│  │ Graph       │  │ Summary  │  │ Retriever │  │ RAG            │  │
│  │ Builder     │  │ Generator│  │ Vector    │  │ Basic Q&A      │  │
│  │ BFS/Import  │  │ LLM-based│  │ Search    │  │ Pipeline       │  │
│  └─────────────┘  └──────────┘  └───────────┘  └────────────────┘  │
└──────────┬──────────────┬───────────────┬───────────────────────────┘
           │              │               │
    ┌──────▼──────┐ ┌─────▼─────┐  ┌──────▼──────┐
    │  PostgreSQL │ │  Qdrant   │  │   Ollama    │
    │  Sessions   │ │  Vectors  │  │  Embeddings │
    │  Messages   │ │  Chunks   │  │  (Local)    │
    └─────────────┘ └───────────┘  └─────────────┘
```

## Data Flow

```
GitHub URL
  → Clone repository (shallow, --depth 1)
  → Filter files (ignore node_modules, .git, binaries, lock files)
  → For each file:
      → Detect language from extension
      → Parse into AST using tree-sitter
      → Run language-specific queries to extract nodes (functions, classes, imports)
      → Build chunks with metadata (file path, element type, parent class, line range)
  → Embed all chunks using Ollama (qwen3-embedding:0.6b) or Gemini API
  → Store vectors + payloads in Qdrant
  → Build dependency graph from import statements
  → Generate repo summary via LLM
  → Store graph + summary as special chunks in Qdrant

User asks a question
  → Agent receives question + conversation history
  → Agent decides which tools to use (search_code, get_dependencies, trace_path, etc.)
  → Executes tools → gets results → reasons → may call more tools
  → Generates final answer grounded in actual code
  → Streams response via SSE to frontend
  → Saves messages to PostgreSQL for session persistence
```

## Tech Stack

### Backend
| Component | Technology |
|-----------|-----------|
| API Framework | FastAPI with SSE streaming |
| AST Parsing | tree-sitter (18 language grammars) |
| Agent Framework | LangGraph (state machine with function calling) |
| LLM | Groq (Llama 4 Scout) via LiteLLM |
| Embeddings | Ollama (qwen3-embedding:0.6b) / Gemini API |
| Vector Database | Qdrant (Docker) |
| Relational Database | PostgreSQL 17 (Docker) |
| ORM | SQLAlchemy |

### Frontend
| Component | Technology |
|-----------|-----------|
| Framework | React 18 + TypeScript |
| Build Tool | Vite |
| Styling | Tailwind CSS v4 + shadcn/ui |
| Code Editor | Monaco Editor (read-only) |
| Data Fetching | TanStack Query v5 |
| Routing | React Router v7 |
| Markdown | react-markdown + rehype-highlight |
| Icons | lucide-react + devicons-react |
| Command Palette | cmdk |
| Notifications | Sonner |

### Infrastructure
| Component | Technology |
|-----------|-----------|
| Containerization | Docker Compose |
| Embedding Server | Ollama (local, CPU) |
| Vector Storage | Qdrant (Docker) |
| Database | PostgreSQL 17 (Docker) |

## Supported Languages

Python, JavaScript, TypeScript, Java, Go, Rust, C, C++, C#, Ruby, PHP, Kotlin, Scala, Swift, Bash, SQL, CSS, HTML — plus YAML, JSON, Markdown for config/docs.

## Project Structure

```
RepoMind/
├── app/                          # Backend (Python/FastAPI)
│   ├── main.py                   # FastAPI app entry point
│   ├── pipeline.py               # Glue: clone → chunk → index
│   │
│   ├── repo_extractor/           # Step 1-2: Clone & filter repos
│   │   ├── repo_cloner.py        # Git shallow clone
│   │   ├── file_scanner.py       # Walk directory tree
│   │   ├── file_filter.py        # Filter by extension/size
│   │   ├── language_detector.py  # Extension → language mapping
│   │   ├── config.py             # Ignored dirs, denied extensions
│   │   └── models.py             # FileData, RepoData
│   │
│   ├── chunker/                  # Step 3: AST-based code chunking
│   │   ├── chunk_builder.py      # File → AST → queries → chunks
│   │   ├── language_loader.py    # tree-sitter parser factory
│   │   ├── query_loader.py       # Dynamic query loading per language
│   │   ├── encoding_utils.py     # File encoding detection
│   │   ├── queries/              # Tree-sitter S-expression queries
│   │   │   ├── python.py         # 88 Python queries
│   │   │   ├── javascript.py     # 87 JavaScript queries
│   │   │   ├── typescript.py     # 87 TypeScript queries
│   │   │   └── ...               # 18 languages total
│   │   └── utils/
│   │       ├── tree_sitter_compat.py  # Query execution compatibility
│   │       ├── logging.py
│   │       └── text_utils.py
│   │
│   ├── indexer/                  # Step 5: Embed + store
│   │   ├── embedder.py           # LiteLLM embedding (Ollama/Gemini)
│   │   ├── store.py              # Qdrant client wrapper
│   │   ├── indexer.py            # Orchestrates embed → store
│   │   ├── rate_limiter.py       # Token bucket rate limiter
│   │   ├── progress.py           # Job progress tracking with ETA
│   │   └── models.py
│   │
│   ├── retriever/                # Step 6: Vector search
│   │   ├── retriever.py          # Query → embed → Qdrant search → results
│   │   └── models.py
│   │
│   ├── rag/                      # Step 6b: Basic RAG
│   │   ├── rag.py                # Retrieve → format prompt → LLM → answer
│   │   ├── prompts.py            # System prompt for RepoMind
│   │   └── models.py
│   │
│   ├── graph/                    # Step 7: Dependency graph
│   │   ├── builder.py            # Parse imports via AST → adjacency list
│   │   ├── traversal.py          # BFS: dependencies, dependents, trace path
│   │   └── models.py             # DependencyGraph, Edge
│   │
│   ├── summarizer/               # Step 8: AI summaries
│   │   ├── file_summarizer.py    # Per-file summary with graph context
│   │   ├── repo_summarizer.py    # Architecture overview (single LLM call)
│   │   └── models.py
│   │
│   ├── agent/                    # Step 9: Agentic RAG
│   │   ├── agent.py              # LangGraph state machine + guardrails
│   │   ├── tools.py              # 8 tools with function calling definitions
│   │   ├── prompts.py            # Agent system prompt + guardrails
│   │   └── models.py             # AgentState, AgentResponse
│   │
│   ├── api/                      # REST API
│   │   ├── routes_v1.py          # All /api/v1/ endpoints (12+)
│   │   └── schemas.py            # Pydantic request/response models
│   │
│   ├── db/                       # Database layer
│   │   ├── engine.py             # SQLAlchemy engine + session factory
│   │   ├── models.py             # Session, Message ORM models
│   │   └── session_store.py      # CRUD for chat sessions
│   │
│   └── config/
│       └── settings.py           # All env vars + model config
│
├── frontend/                     # Frontend (React/TypeScript)
│   ├── src/
│   │   ├── main.tsx              # Entry point + providers + routing
│   │   ├── app/
│   │   │   ├── App.tsx           # 4-panel layout + state management
│   │   │   ├── lib/
│   │   │   │   └── api.ts        # API client + SSE streaming
│   │   │   └── components/
│   │   │       ├── sessions-sidebar.tsx   # Chat sessions grouped by repo
│   │   │       ├── file-explorer.tsx      # File tree with language icons
│   │   │       ├── chat-panel.tsx         # SSE chat with markdown + syntax highlighting
│   │   │       ├── context-panel.tsx      # Monaco editor + deps + AI summary
│   │   │       ├── command-palette.tsx    # Cmd+K fuzzy search
│   │   │       ├── add-repo-dialog.tsx    # Add repo modal
│   │   │       ├── skeleton-panels.tsx    # Loading skeletons
│   │   │       ├── file-icon.tsx          # 30+ language-specific file icons
│   │   │       └── ui/                    # shadcn/ui component library
│   │   └── styles/
│   └── index.html
│
├── docker-compose.yml            # Qdrant + PostgreSQL
├── pyproject.toml                # Python dependencies
└── .env                          # API keys (gitignored)
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/repo` | Index a GitHub repo (background processing) |
| `GET` | `/api/v1/status/{repo_id}` | Indexing progress, batch count, ETA |
| `POST` | `/api/v1/cancel/{repo_id}` | Cancel indexing + cleanup |
| `GET` | `/api/v1/repos` | List all indexed repos |
| `POST` | `/api/v1/chat` | Chat with agent (SSE stream) |
| `GET` | `/api/v1/treelist/{repo_id}` | File tree structure |
| `GET` | `/api/v1/graph/{repo_id}` | Dependency graph |
| `GET` | `/api/v1/file/{repo_id}/{path}` | File content + dependencies |
| `GET` | `/api/v1/summary/{repo_id}/file` | AI file summary (lazy cached) |
| `GET` | `/api/v1/sessions/{repo_id}` | List chat sessions |
| `GET` | `/api/v1/sessions/{repo_id}/{id}` | Get session messages |
| `DELETE` | `/api/v1/sessions/{repo_id}/{id}` | Delete session |

## Agent Tools

The LangGraph agent uses function calling with 8 tools:

| Tool | Description |
|------|-------------|
| `search_code(query)` | Semantic vector search across all code chunks |
| `search_by_type(element_type, query)` | Filter by type: function, class, import, variable |
| `get_repo_summary()` | Full architecture overview of the repository |
| `get_file_summary(file_path)` | AI-generated summary of a specific file |
| `get_file_chunks(file_path)` | All code chunks for a file |
| `list_files()` | List all files in the repository |
| `get_dependencies(file_path)` | What a file imports and who imports it |
| `trace_path(source, target)` | Find shortest import chain between two files |

## Getting Started

### Prerequisites

- Python 3.12+
- Node.js 18+ with pnpm
- Docker & Docker Compose
- Ollama (for local embeddings)

### Setup

```bash
# 1. Clone the repo
git clone https://github.com/gw-dg/RepoMind.git
cd RepoMind

# 2. Start infrastructure
sudo docker compose up -d

# 3. Install Ollama + embedding model
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3-embedding:0.6b

# 4. Configure environment
cp .env.example .env
# Add your GROQ_API_KEY (required) and GEMINI_API_KEY (optional)

# 5. Install backend dependencies
uv sync

# 6. Start backend
uv run uvicorn app.main:app --port 8000

# 7. Install frontend dependencies (new terminal)
cd frontend
pnpm install

# 8. Start frontend
pnpm dev
```

Open `http://localhost:5173` — click the `+` button to index a GitHub repo.

## Future Enhancements

### Distributed System Architecture

For production-scale deployment handling thousands of repos and concurrent users:

```
                    ┌─────────────┐
                    │   Nginx     │
                    │   Load      │
                    │   Balancer  │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
       ┌──────▼──────┐ ┌──▼───┐ ┌──────▼──────┐
       │ FastAPI      │ │ ...  │ │ FastAPI      │
       │ Instance 1   │ │      │ │ Instance N   │
       └──────┬───────┘ └──┬───┘ └──────┬───────┘
              │            │            │
       ┌──────▼────────────▼────────────▼──────┐
       │              Redis                     │
       │  • Job queue (Celery broker)           │
       │  • Progress tracking                   │
       │  • Rate limit counters                 │
       │  • Session cache                       │
       └──────┬────────────────────────┬───────┘
              │                        │
    ┌─────────▼──────────┐   ┌────────▼─────────┐
    │  Celery Workers    │   │  Celery Workers   │
    │  • Clone repos     │   │  • Embed chunks   │
    │  • Parse AST       │   │  • Build graphs   │
    │  • Chunk files     │   │  • Generate sums   │
    └────────────────────┘   └──────────────────┘
```

**Planned distributed features:**

- **Celery + Redis** — background job queue replacing in-memory threads
- **Differential indexing** — hash file contents, only re-embed changed files
- **Error recovery** — per-batch checkpointing in Redis, resume from last successful batch
- **Horizontal scaling** — stateless API instances behind load balancer
- **GPU workers** — dedicated embedding workers with GPU for 50x faster indexing
- **Kubernetes** — auto-scaling worker pods based on queue depth

### Other Planned Features

- **Authentication** — API keys, user accounts, repo ownership
- **Token-level streaming** — stream LLM output token by token
- **Visual dependency graph** — interactive node-link diagram (React Flow)
- **Code editing suggestions** — agent suggests changes following repo conventions
- **Multi-repo queries** — search across multiple indexed repos
- **Webhook indexing** — auto re-index on GitHub push events
- **Fine-tuned embeddings** — domain-specific embedding model trained on code

## License

MIT