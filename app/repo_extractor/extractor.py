from ..config.settings import get_settings
from .repo_cloner import clone_repo
from .file_scanner import scan_files
from .file_filter import filter_files
from .language_detector import detect_language, get_language_for_file
from .models import RepoData, FileData


def extract_github(github_url: str):
    clone_path = get_settings().clone_path
    repo_path = clone_repo(github_url, clone_path)
    files = scan_files(repo_path)
    filtered_files = filter_files(files)
    languages_detected = detect_language(filtered_files)
    file_data = []

    for file in filtered_files:
        with open(file, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        
        language = get_language_for_file(file)
        file_data.append(
            FileData(
                path=file,
                content=content,
                size=len(content),
                language=language
            )
        )
    
    repo = RepoData(
        name=github_url.strip().rstrip("/").split("/")[-1].removesuffix(".git"),
        path=repo_path,
        languages=languages_detected,
        files=file_data
    )

    return repo