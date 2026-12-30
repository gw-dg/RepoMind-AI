from typing import List
from pydantic import BaseModel


class FileData(BaseModel):
    path: str
    content: str
    size: int
    language: str
    is_test: bool = False
    is_eval: bool = False


class RepoData(BaseModel):
    name: str
    path: str
    source_url: str = ""
    languages: List[str]
    files: List[FileData]
    secret_findings: List[str] = []
