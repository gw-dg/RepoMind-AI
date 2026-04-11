from pydantic import BaseModel


class FileSummary(BaseModel):
    file_path: str
    language: str
    summary: str
    dependencies: list[str]     # files this file imports
    dependents: list[str]       # files that import this file


class RepoSummary(BaseModel):
    repo_id: str
    summary: str
    file_count: int
    languages: list[str]
    file_summaries: list[FileSummary]
