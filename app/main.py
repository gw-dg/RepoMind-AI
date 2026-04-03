from fastapi import FastAPI
from .repo_extractor.extractor import extract_github

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Repo Extractor Running"}

@app.post("/extract")
def extract(github_url: str):
    repo = extract_github(github_url)
    file_names = [f.path for f in repo.files]   # existing FileData.path
    return {
        "repo": repo.name,
        "languages" : repo.languages,
        "files": len(repo.files),
        "file_names": file_names
    }