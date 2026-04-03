import os

def detect_language(files):
    extensions = set()
    languages = []

    for file in files:
        name = os.path.basename(file).lower()
        ext = os.path.splitext(name)[1]

        extensions.add(ext)

        # special filenames (no extension)
        if name == "makefile":
            languages.append("makefile")
        elif name == "dockerfile":
            languages.append("docker")
        elif name == "cmakelists.txt":
            languages.append("cmake")
        elif name == "requirements.txt":
            languages.append("python-dependencies")
        elif name == "package.json":
            languages.append("node-config")
        elif name == "pom.xml":
            languages.append("maven")
        elif name == "build.gradle":
            languages.append("gradle")

    extension_map = {
        ".py": "python",
        ".pyw": "python",

        ".js": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",

        ".ts": "typescript",
        ".tsx": "typescript",
        ".jsx": "javascript-react",
        ".tsx": "typescript-react",

        ".cpp": "cpp",
        ".cc": "cpp",
        ".cxx": "cpp",
        ".hpp": "cpp",
        ".h": "c/cpp",

        ".c": "c",

        ".java": "java",
        ".kt": "kotlin",
        ".kts": "kotlin",

        ".go": "go",
        ".rs": "rust",
        ".swift": "swift",
        ".scala": "scala",

        ".php": "php",
        ".rb": "ruby",
        ".pl": "perl",
        ".lua": "lua",

        ".cs": "csharp",
        ".fs": "fsharp",
        ".vb": "vb.net",

        ".r": "r",
        ".jl": "julia",
        ".m": "matlab",

        ".html": "html",
        ".htm": "html",
        ".css": "css",
        ".scss": "scss",
        ".sass": "sass",
        ".less": "less",

        ".xml": "xml",
        ".json": "json",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",
        ".ini": "ini",
        ".cfg": "config",
        ".conf": "config",

        ".sh": "bash",
        ".bash": "bash",
        ".zsh": "zsh",
        ".fish": "fish",
        ".ps1": "powershell",
        ".bat": "batch",
        ".cmd": "batch",

        ".sql": "sql",

        ".md": "markdown",
        ".rst": "restructuredtext",
        ".txt": "text",

        ".tex": "latex",

        ".dockerignore": "docker",
        ".gitignore": "git",
        ".gitattributes": "git",

        ".lock": "lockfile",

        ".ipynb": "jupyter-notebook",

        ".vue": "vue",
        ".svelte": "svelte",

        ".dart": "dart",
        ".ex": "elixir",
        ".exs": "elixir",
        ".erl": "erlang",
        ".hrl": "erlang",

        ".zig": "zig",
        ".nim": "nim",
        ".cr": "crystal",

        ".wasm": "webassembly",
        ".asm": "assembly",
        ".s": "assembly"
    }

    for ext in extensions:
        if ext in extension_map:
            languages.append(extension_map[ext])

    return list(set(languages))


def get_language_for_file(file_path):
    name = os.path.basename(file_path).lower()
    ext = os.path.splitext(name)[1]

    # special filenames (no extension)
    if name == "makefile":
        return "makefile"
    elif name == "dockerfile":
        return "docker"
    elif name == "cmakelists.txt":
        return "cmake"
    elif name == "requirements.txt":
        return "python-dependencies"
    elif name == "package.json":
        return "node-config"
    elif name == "pom.xml":
        return "maven"
    elif name == "build.gradle":
        return "gradle"

    extension_map = {
        ".py": "python",
        ".pyw": "python",

        ".js": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",

        ".ts": "typescript",
        ".tsx": "typescript",
        ".jsx": "javascript-react",
        ".tsx": "typescript-react",

        ".cpp": "cpp",
        ".cc": "cpp",
        ".cxx": "cpp",
        ".hpp": "cpp",
        ".h": "c/cpp",

        ".c": "c",

        ".java": "java",
        ".kt": "kotlin",
        ".kts": "kotlin",

        ".go": "go",
        ".rs": "rust",
        ".swift": "swift",
        ".scala": "scala",

        ".php": "php",
        ".rb": "ruby",
        ".pl": "perl",
        ".lua": "lua",

        ".cs": "csharp",
        ".fs": "fsharp",
        ".vb": "vb.net",

        ".r": "r",
        ".jl": "julia",
        ".m": "matlab",

        ".html": "html",
        ".htm": "html",
        ".css": "css",
        ".scss": "scss",
        ".sass": "sass",
        ".less": "less",

        ".xml": "xml",
        ".json": "json",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",
        ".ini": "ini",
        ".cfg": "config",
        ".conf": "config",

        ".sh": "bash",
        ".bash": "bash",
        ".zsh": "zsh",
        ".fish": "fish",
        ".ps1": "powershell",
        ".bat": "batch",
        ".cmd": "batch",

        ".sql": "sql",

        ".md": "markdown",
        ".rst": "restructuredtext",
        ".txt": "text",
        ".tex": "latex",

        ".dockerignore": "docker",
        ".gitignore": "git",
        ".gitattributes": "git",

        ".lock": "lockfile",

        ".ipynb": "jupyter-notebook",

        ".vue": "vue",
        ".svelte": "svelte",

        ".dart": "dart",
        ".ex": "elixir",
        ".exs": "elixir",
        ".erl": "erlang",
        ".hrl": "erlang",

        ".zig": "zig",
        ".nim": "nim",
        ".cr": "crystal",

        ".wasm": "webassembly",
        ".asm": "assembly",
        ".s": "assembly"
    }

    return extension_map.get(ext, "unknown")