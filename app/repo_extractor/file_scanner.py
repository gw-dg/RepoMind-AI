import os

from .config import IGNORED_DIRS


def scan_files(repo_path: str) -> list[str]:
    """Recursively list non-ignored files in a repository directory."""
    file_paths: list[str] = []

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        for file in sorted(files):
            full_path = os.path.join(root, file)
            file_paths.append(full_path)

    return file_paths
