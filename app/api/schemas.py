from pydantic import BaseModel


# --- Repo ---

class RepoRequest(BaseModel):
    github_url: str


class RepoResponse(BaseModel):
    repo_id: str
    status: str
    message: str


class RepoStatusResponse(BaseModel):
    repo_id: str
    status: str  # "processing", "done", "failed", "not_found"
    progress: int  # 0-100
    total_chunks: int
    indexed_chunks: int
    message: str


# --- Chat ---

class ChatRequest(BaseModel):
    repo_id: str
    question: str


# --- Tree ---

class TreeNode(BaseModel):
    name: str
    path: str
    type: str  # "file" or "directory"
    children: list["TreeNode"] = []


class TreeResponse(BaseModel):
    repo_id: str
    tree: list[TreeNode]


# --- Graph ---

class GraphEdgeResponse(BaseModel):
    source: str
    target: str


class GraphResponse(BaseModel):
    repo_id: str
    nodes: int
    edges: int
    graph: list[GraphEdgeResponse]


# --- File ---

class FileResponse(BaseModel):
    file_path: str
    language: str
    content: str
    lines: int
    dependencies: list[str]
    dependents: list[str]


# --- Cancel ---

class CancelResponse(BaseModel):
    repo_id: str
    status: str
    message: str
