from pydantic import BaseModel

from ..retriever.models import RetrievalResultData


class RAGResponse(BaseModel):
    answer: str
    sources: list[RetrievalResultData]
    repo_id: str
    query: str
