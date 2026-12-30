"""Authoritative file-filtering and secret-exclusion configuration for RepoMind."""

from __future__ import annotations

IGNORED_DIRS: set[str] = {
    "node_modules",
    ".git",
    ".hg",
    ".svn",
    "dist",
    "build",
    "__pycache__",
    "venv",
    ".venv",
    "env",
    ".next",
    ".nuxt",
    "target",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".vite",
    ".tox",
    ".cache",
    "coverage",
    "htmlcov",
    ".staging",
    "reports",
}

TEST_DIRS: set[str] = {"test", "tests", "__tests__", "spec", "specs"}

EVAL_DIRS: set[str] = {"evals", "eval", "benchmarks", "benchmark"}

ALLOWED_EXTENSIONS: set[str] = {
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".mts",
    ".cts",
    ".tsx",
    ".jsx",
    ".cpp",
    ".cc",
    ".cxx",
    ".c",
    ".h",
    ".hpp",
    ".java",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".kt",
    ".kts",
    ".cs",
    ".scala",
    ".swift",
    ".sh",
    ".bash",
    ".zsh",
    ".sql",
    ".css",
    ".html",
    ".htm",
    ".md",
    ".markdown",
    ".json",
    ".jsonc",
    ".yaml",
    ".yml",
    ".toml",
}

EXTENSIONLESS_ALLOWED_NAMES: set[str] = {
    "dockerfile",
    "makefile",
    "jenkinsfile",
    "procfile",
    "readme",
    "license",
}

DENIED_EXTENSIONS: set[str] = {
    ".ico",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".svg",
    ".webp",
    ".tiff",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".bz2",
    ".7z",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".pyc",
    ".pyo",
    ".class",
    ".o",
    ".a",
    ".sqlite",
    ".db",
    ".bin",
}

DENIED_FILENAMES: set[str] = {
    "package-lock.json",
    "npm-shrinkwrap.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "composer.lock",
    "gemfile.lock",
    "cargo.lock",
    "go.sum",
    "poetry.lock",
    "pipfile.lock",
    "uv.lock",
}

SENSITIVE_FILENAMES: set[str] = {
    ".env",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".htpasswd",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    ".dockercfg",
    "credentials.json",
    "secrets.json",
    "service-account.json",
    "service_account.json",
}

SENSITIVE_PREFIXES: tuple[str, ...] = (".env.",)

ENV_TEMPLATE_FILENAMES: set[str] = {
    ".env.example",
    ".env.sample",
    ".env.template",
    ".env.dist",
}

SENSITIVE_EXTENSIONS: set[str] = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".keystore",
    ".jks",
    ".der",
    ".kdbx",
    ".crt",
    ".csr",
}

MAX_FILE_SIZE = 1_000_000  # 1 MB
