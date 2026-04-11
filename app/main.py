from fastapi import FastAPI

from .api.routes_agent import router as agent_router
from .api.routes_chat import router as chat_router
from .api.routes_graph import router as graph_router
from .api.routes_repo import router as repo_router
from .api.routes_summary import router as summary_router

app = FastAPI(
    title="RepoMind",
    description="AI agent for understanding codebases",
)

app.include_router(repo_router)
app.include_router(chat_router)
app.include_router(graph_router)
app.include_router(summary_router)
app.include_router(agent_router)


@app.get("/")
def home():
    return {"message": "RepoMind is running"}
