from __future__ import annotations

from pathlib import Path

from ..config.settings import get_settings
from .file_filter import get_eligible_repo_files, scan_and_sanitize_secrets
from .language_detector import detect_language, get_language_for_file
from .models import FileData, RepoData
from .repo_cloner import clone_repo, normalize_git_url


def extract_github(github_url: str) -> RepoData:
    settings = get_settings()
    identity = normalize_git_url(github_url)
    repo_path = clone_repo(github_url, settings.clone_path, repo_id=identity.repo_id)

    extra_ignored = set(settings.extra_ignored_dirs or [])
    filtered_files = get_eligible_repo_files(
        repo_path,
        include_tests=not settings.exclude_tests_from_index,
        extra_ignored_dirs=extra_ignored,
    )

    file_data: list[FileData] = []
    secret_findings: list[str] = []
    root_path = Path(repo_path).resolve()

    for file in filtered_files:
        with open(file, "r", encoding="utf-8", errors="ignore") as f:
            raw_content = f.read()

        try:
            rel_path = Path(file).resolve().relative_to(root_path).as_posix()
        except ValueError:
            rel_path = file.replace("\\", "/")

        should_exclude, sanitized_content, matched_rules = scan_and_sanitize_secrets(
            raw_content, rel_path
        )
        if matched_rules:
            secret_findings.append(f"{rel_path}: {','.join(matched_rules)}")
        if should_exclude:
            continue

        language = get_language_for_file(file)
        file_data.append(
            FileData(
                path=file,
                content=sanitized_content,
                size=len(sanitized_content),
                language=language,
            )
        )

    languages_detected = detect_language([fd.path for fd in file_data])

    return RepoData(
        name=identity.repo_id,
        path=repo_path,
        source_url=identity.canonical_url,
        languages=languages_detected,
        files=file_data,
        secret_findings=secret_findings,
    )
