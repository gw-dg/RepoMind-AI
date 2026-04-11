from pydantic import BaseModel


# --- Repo ---

class RepoRequest(BaseModel):
    github_url: str


class RepoResponse(BaseModel):
    repo_id: str
    total_files: int
    chunked_files: int
    total_chunks: int
    indexed_chunks: int
    processing_time: float


class RepoStatusResponse(BaseModel):
    repo_id: str
    indexed: bool
    chunks: int


# --- Chat ---

class ChatRequest(BaseModel):
    repo_id: str
    question: str
    top_k: int = 5
    language: str | None = None
    element_type: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    repo_id: str
    question: str


# --- Graph ---

class GraphEdgeResponse(BaseModel):
    source: str
    target: str
    import_name: str


class GraphResponse(BaseModel):
    repo_id: str
    nodes: int
    edges: int
    graph: list[GraphEdgeResponse]


class DependenciesResponse(BaseModel):
    file_path: str
    dependencies: list[str]
    dependents: list[str]


# --- Summary ---

class FileSummaryResponse(BaseModel):
    file_path: str
    language: str
    summary: str
    dependencies: list[str]
    dependents: list[str]


class RepoSummaryResponse(BaseModel):
    repo_id: str
    summary: str
    file_count: int
    languages: list[str]
    file_summaries: list[FileSummaryResponse]
