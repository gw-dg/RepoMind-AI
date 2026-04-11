from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes_v1 import router as v1_router

app = FastAPI(
    title="RepoMind",
    description="AI agent for understanding codebases",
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
