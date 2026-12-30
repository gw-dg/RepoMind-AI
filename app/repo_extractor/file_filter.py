"""Centralized repository file filtering, binary detection, and secret scanning."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from .config import (
    DENIED_EXTENSIONS,
    DENIED_FILENAMES,
    ENV_TEMPLATE_FILENAMES,
    EVAL_DIRS,
    IGNORED_DIRS,
    MAX_FILE_SIZE,
    SENSITIVE_EXTENSIONS,
    SENSITIVE_FILENAMES,
    SENSITIVE_PREFIXES,
    TEST_DIRS,
)

logger = logging.getLogger(__name__)

# Credential signatures — matches are NEVER logged or stored raw.
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key_block", re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+|DSA\s+|PGP\s+)?PRIVATE\s+KEY-----")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{24,}\b")),
    ("github_fine_grained_token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("groq_api_key", re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
]


def is_env_template_filename(filename: str) -> bool:
    """Return True for explicitly allowlisted env template files (.env.example, etc.)."""
    return os.path.basename(filename).lower() in ENV_TEMPLATE_FILENAMES


def is_sensitive_filename(file_path: str) -> bool:
    """Check whether a filename or extension represents credentials, keys, or secrets."""
    basename = os.path.basename(file_path).lower()
    if basename in ENV_TEMPLATE_FILENAMES:
        return False
    if basename in SENSITIVE_FILENAMES:
        return True
    if any(basename.startswith(prefix) for prefix in SENSITIVE_PREFIXES):
        return True
    ext = os.path.splitext(basename)[1].lower()
    if ext in SENSITIVE_EXTENSIONS:
        return True
    return False


def is_binary_bytes(sample: bytes) -> bool:
    """Heuristic check for binary files using NUL bytes."""
    return b"\x00" in sample


def is_binary_file(file_path: str | Path) -> bool:
    """Read up to 4 KB and determine if the file appears binary."""
    try:
        with open(file_path, "rb") as f:
            sample = f.read(4096)
        return is_binary_bytes(sample)
    except OSError:
        return True


def scan_and_sanitize_secrets(
    content: str,
    file_path: str,
) -> tuple[bool, str, list[str]]:
    """
    Scan text content for real secrets.

    Returns:
        (should_exclude_file, sanitized_content, matched_rule_names)
    For template files (.env.example etc.), real credential tokens are redacted so
    non-secret config keys remain searchable. For other files, real secrets cause
    the file to be excluded and flagged safely (without logging secret values).
    """
    matched_rules: list[str] = []
    sanitized = content
    is_template = is_env_template_filename(file_path)

    for rule_name, pattern in _SECRET_PATTERNS:
        if pattern.search(sanitized):
            matched_rules.append(rule_name)
            if is_template:
                sanitized = pattern.sub("<REDACTED_SECRET>", sanitized)

    if matched_rules:
        rel_display = file_path.replace("\\", "/")
        logger.warning(
            "Sensitive credential pattern detected in %s (%s); %s",
            rel_display,
            ", ".join(matched_rules),
            "sanitized template" if is_template else "excluded from indexing (rotate credential if real)",
        )
        return (not is_template), sanitized, matched_rules

    return False, content, []


def classify_path_role(rel_posix_path: str) -> tuple[bool, bool]:
    """Return (is_test, is_eval) flags for a repository-relative POSIX path."""
    lower_parts = [p.lower() for p in Path(rel_posix_path).parts]
    base = os.path.basename(rel_posix_path).lower()
    is_test = any(p in TEST_DIRS for p in lower_parts[:-1]) or base.startswith("test_") or base.endswith((".test.ts", ".test.tsx", ".spec.ts", ".spec.tsx"))
    is_eval = any(p in EVAL_DIRS for p in lower_parts[:-1])
    return is_test, is_eval


def is_path_eligible(
    file_path: str,
    repo_root: str | Path | None = None,
    *,
    include_tests: bool = True,
    include_evals: bool = True,
    extra_ignored_dirs: set[str] | None = None,
    check_size: bool = True,
    check_binary: bool = False,
) -> bool:
    """Single authoritative eligibility check for a file path."""
    ignored = IGNORED_DIRS | (extra_ignored_dirs or set())

    rel_str = file_path
    if repo_root is not None:
        try:
            rel_str = Path(file_path).resolve().relative_to(Path(repo_root).resolve()).as_posix()
        except ValueError:
            rel_str = file_path.replace("\\", "/")

    parts = Path(rel_str).parts
    if any(part in ignored for part in parts[:-1] if part not in {"", "."}):
        return False
    # Also guard exact ignored dir component at any depth
    if any(part in ignored for part in parts):
        return False

    if not include_tests or not include_evals:
        is_test, is_eval = classify_path_role(rel_str)
        if not include_tests and is_test:
            return False
        if not include_evals and is_eval:
            return False

    if is_sensitive_filename(file_path):
        return False

    basename = os.path.basename(file_path).lower()
    if basename in DENIED_FILENAMES:
        return False

    ext = os.path.splitext(basename)[1].lower()
    if ext in DENIED_EXTENSIONS:
        return False

    if check_size:
        try:
            if os.path.getsize(file_path) > MAX_FILE_SIZE:
                return False
        except OSError:
            return False

    if check_binary and is_binary_file(file_path):
        return False

    return True


def filter_files(
    file_paths: list[str],
    repo_root: str | Path | None = None,
    *,
    include_tests: bool = True,
    include_evals: bool = True,
    extra_ignored_dirs: set[str] | None = None,
) -> list[str]:
    """Filter a list of file paths using the centralized filtering policy."""
    return [
        fp
        for fp in file_paths
        if is_path_eligible(
            fp,
            repo_root=repo_root,
            include_tests=include_tests,
            include_evals=include_evals,
            extra_ignored_dirs=extra_ignored_dirs,
            check_size=True,
            check_binary=True,
        )
    ]


def get_eligible_repo_files(
    repo_root: str | Path,
    *,
    include_tests: bool = True,
    include_evals: bool = True,
    extra_ignored_dirs: set[str] | None = None,
) -> list[str]:
    """Walk repo_root once and return all eligible files under the authoritative policy."""
    root = Path(repo_root).resolve()
    ignored = IGNORED_DIRS | (extra_ignored_dirs or set())
    candidates: list[str] = []

    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in ignored and not os.path.islink(os.path.join(dirpath, d)))
        for name in sorted(files):
            full_path = os.path.join(dirpath, name)
            if os.path.islink(full_path):
                # Reject symlinks escaping repo_root cleanly
                try:
                    if not Path(full_path).resolve().is_relative_to(root):
                        continue
                except OSError:
                    continue
            if is_path_eligible(
                full_path,
                repo_root=root,
                include_tests=include_tests,
                include_evals=include_evals,
                extra_ignored_dirs=extra_ignored_dirs,
                check_size=True,
                check_binary=True,
            ):
                candidates.append(full_path)

    return candidates
