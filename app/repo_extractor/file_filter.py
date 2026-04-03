import os
from .config import IGNORED_DIRS, ALLOWED_EXTENSIONS, DENIED_EXTENSIONS, DENIED_FILENAMES, MAX_FILE_SIZE

def filter_files(file_paths):
    filtered = []
    for file in file_paths:
        if any(ignored in file for ignored in IGNORED_DIRS):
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