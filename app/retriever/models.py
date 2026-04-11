from pydantic import BaseModel


class RetrievalResultData(BaseModel):
    text: str
    score: float
    file_path: str
    element_type: str
    name: str
    language: str
    start_line: int
    end_line: int
    parent: str | None = None