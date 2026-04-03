from pydantic import BaseModel
from typing import List


class FileData(BaseModel):
    path: str
    content: str
    size: int
    language: str


class RepoData(BaseModel):
    name: str
    path: str
    languages: List[str]
    files: List[FileData]