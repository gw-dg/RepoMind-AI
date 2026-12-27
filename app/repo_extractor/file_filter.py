import os
from pathlib import Path

from .config import ALLOWED_EXTENSIONS, DENIED_EXTENSIONS, DENIED_FILENAMES, IGNORED_DIRS, MAX_FILE_SIZE


def filter_files(file_paths):
    filtered = []
    for file in file_paths:
        parts = Path(file).parts
        if any(part in IGNORED_DIRS for part in parts):
            continue

        basename = os.path.basename(file).lower()
        if basename in DENIED_FILENAMES:
            continue

        ext = os.path.splitext(file)[1].lower()
        if ext in DENIED_EXTENSIONS:
            continue

        # if ext not in ALLOWED_EXTENSIONS:
            # continue

        if os.path.getsize(file) > MAX_FILE_SIZE:
            continue
        
        filtered.append(file)

    return filtered