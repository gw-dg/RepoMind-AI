"""Secure Git repository cloning and canonical collision-resistant repo identity."""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import shutil
import socket
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from ..config.settings import get_settings

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_GIT_OPTION_ESCAPE_RE = re.compile(r"\s")


@dataclass(frozen=True)
class NormalizedRepoIdentity:
    canonical_url: str
    host: str
    owner: str
    repo: str
    repo_id: str


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _assert_host_resolves_publicly(hostname: str) -> None:
    """Reject hostnames resolving to loopback, link-local, private, or reserved IPs."""
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_forbidden_ip(ip_literal):
            raise ValueError(f"Repository host '{hostname}' is not a public IP address")
        return

    try:
        infos = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Could not resolve repository host '{hostname}': {exc}") from exc

    if not infos:
        raise ValueError(f"Repository host '{hostname}' resolved to no addresses")

    for info in infos:
        addr = info[4][0].split("%")[0]
        ip_obj = ipaddress.ip_address(addr)
        if _is_forbidden_ip(ip_obj):
            raise ValueError(
                f"Repository host '{hostname}' resolves to restricted network address"
            )


def normalize_git_url(raw_url: str) -> NormalizedRepoIdentity:
    """
    Validate and canonicalize a repository URL into a deterministic,
    collision-resistant repo identifier.
    """
    if not raw_url or not isinstance(raw_url, str):
        raise ValueError("Repository URL must not be empty")

    url = raw_url.strip()
    if not url or url.startswith("-") or "\x00" in url or _GIT_OPTION_ESCAPE_RE.search(url):
        raise ValueError("Invalid repository URL")

    if url.lower().startswith("file://") or "://" not in url:
        raise ValueError("Only explicit HTTPS repository URLs are allowed")

    parsed = urlparse(url)
    settings = get_settings()

    scheme = parsed.scheme.lower()
    allowed_schemes = {s.lower() for s in settings.allowed_git_schemes}
    if scheme not in allowed_schemes:
        raise ValueError(f"Unsupported URL scheme '{scheme}'")

    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials in repository URL are not allowed")

    if parsed.query or parsed.fragment:
        raise ValueError("Repository URL must not contain query parameters or fragments")

    if parsed.port is not None and parsed.port != 443:
        raise ValueError("Non-standard ports are not allowed for repository URLs")

    hostname = (parsed.hostname or "").lower()
    allowed_hosts = {h.lower() for h in settings.allowed_git_hosts}
    if not hostname or hostname not in allowed_hosts:
        raise ValueError(f"Repository host '{hostname or 'unknown'}' is not allowlisted")

    # Reject literal private/loopback IP hostnames even before DNS lookup
    try:
        ip_literal = ipaddress.ip_address(hostname)
        if _is_forbidden_ip(ip_literal):
            raise ValueError("Private or loopback IP hosts are not allowed")
    except ValueError as exc:
        if "Private" in str(exc):
            raise

    path_parts = [p for p in parsed.path.split("/") if p]
    if len(path_parts) != 2:
        raise ValueError("Repository URL must specify '<owner>/<repo>'")

    owner_raw, repo_raw = path_parts[0], path_parts[1]
    if repo_raw.endswith(".git"):
        repo_raw = repo_raw[:-4]

    if (
        not owner_raw
        or not repo_raw
        or owner_raw in {".", ".."}
        or repo_raw in {".", ".."}
    ):
        raise ValueError("Invalid owner or repository name in URL")

    canonical_owner = owner_raw.lower()
    canonical_repo = repo_raw.lower()
    canonical_url = f"{scheme}://{hostname}/{canonical_owner}/{canonical_repo}"

    owner_slug = _SAFE_SEGMENT_RE.sub("-", owner_raw).strip(".-") or "owner"
    repo_slug = _SAFE_SEGMENT_RE.sub("-", repo_raw).strip(".-") or "repo"
    digest = hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()[:8]
    repo_id = f"{owner_slug}__{repo_slug}-{digest}"

    return NormalizedRepoIdentity(
        canonical_url=canonical_url,
        host=hostname,
        owner=canonical_owner,
        repo=canonical_repo,
        repo_id=repo_id,
    )


def canonical_repo_id(github_url: str) -> str:
    """Return the deterministic, collision-resistant repository ID for a Git URL."""
    return normalize_git_url(github_url).repo_id


def _verify_no_escaping_symlinks(staging_dir: Path) -> None:
    """Ensure no symlink inside staging_dir escapes the directory root."""
    root = staging_dir.resolve()
    for dirpath, dirs, files in os.walk(staging_dir):
        for name in dirs + files:
            candidate = Path(dirpath) / name
            if candidate.is_symlink():
                target = candidate.resolve()
                if not target.is_relative_to(root):
                    raise ValueError(f"Unsafe symlink outside repository root: {name}")


def clone_repo(
    github_url: str,
    clone_path: str,
    repo_id: str | None = None,
) -> str:
    """
    Validate URL, check DNS resolution, clone safely into a staging directory,
    and publish to the final destination without clobbering existing clones on failure.
    """
    identity = normalize_git_url(github_url)
    _assert_host_resolves_publicly(identity.host)

    target_id = repo_id or identity.repo_id
    base_dir = Path(clone_path).resolve()
    staging_parent = base_dir / ".staging"
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging_dir = staging_parent / f"{target_id}-{uuid.uuid4().hex[:8]}"
    final_dir = base_dir / target_id

    if not final_dir.resolve().is_relative_to(base_dir):
        raise ValueError("Invalid destination path for cloned repository")

    safe_env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "TEMP": os.environ.get("TEMP", ""),
        "TMP": os.environ.get("TMP", ""),
        "HOME": os.environ.get("HOME", os.environ.get("USERPROFILE", "")),
        "GIT_TERMINAL_PROMPT": "0",
    }
    safe_env = {k: v for k, v in safe_env.items() if v}

    settings = get_settings()
    try:
        subprocess.run(
            [
                "git",
                "-c", "protocol.file.allow=never",
                "-c", "protocol.allow=user",
                "-c", "submodule.recurse=false",
                "-c", "core.symlinks=false",
                "clone",
                "--depth", "1",
                "--single-branch",
                "--",
                identity.canonical_url,
                str(staging_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=max(10, settings.git_clone_timeout),
            env=safe_env,
        )
        _verify_no_escaping_symlinks(staging_dir)

        backup_dir: Path | None = None
        if final_dir.exists():
            backup_dir = staging_parent / f"{target_id}-backup-{uuid.uuid4().hex[:8]}"
            shutil.move(str(final_dir), str(backup_dir))

        try:
            shutil.move(str(staging_dir), str(final_dir))
        except Exception:
            if backup_dir and backup_dir.exists() and not final_dir.exists():
                shutil.move(str(backup_dir), str(final_dir))
            raise
        else:
            if backup_dir and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

        return str(final_dir)
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f"Git clone failed for {identity.canonical_url}: {err[:300]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Git clone timed out after {settings.git_clone_timeout}s") from exc
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
