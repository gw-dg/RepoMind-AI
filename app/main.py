from fastapi import FastAPI

from .api.routes_chat import router as chat_router
from .api.routes_repo import router as repo_router

app = FastAPI(
    title="RepoMind",
    description="AI agent for understanding codebases",
)

app.include_router(repo_router)
app.include_router(chat_router)


@app.get("/")
def home():
    return {"message": "RepoMind is running"}
