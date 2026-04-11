from pydantic import BaseModel


class Edge(BaseModel):
    source: str          # file that imports
    target: str          # file being imported
    import_name: str     # what was imported (e.g., "clone_repo", "*")


class DependencyGraph(BaseModel):
    """Adjacency list representation of file dependencies."""

    nodes: list[str]                    # all file paths
    edges: list[Edge]                   # all import relationships
    adjacency: dict[str, list[str]]     # source → [targets]
    reverse: dict[str, list[str]]       # target → [sources] (who imports me)
