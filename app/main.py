from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes_v1 import router as v1_router
from .db.engine import create_tables
from .indexer.store import close_qdrant_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()
    try:
        yield
    finally:
        close_qdrant_client()


app = FastAPI(
    title="RepoMind",
    description="AI agent for understanding codebases",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(v1_router)


@app.get("/")
def home():
    return {"message": "RepoMind is running"}
