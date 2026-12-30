#!/usr/bin/env python3
"""
Dynamic Language Loader

Handles loading of Tree-sitter language parsers with efficient caching
and lazy loading for optimal performance.
"""

import importlib
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from tree_sitter import Language, Parser

try:
    import tree_sitter

    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False

from .utils import log_warning


class LanguageLoader:
    """Optimized language loader with enhanced caching"""

    LANGUAGE_MODULES = {
        "bash": "tree_sitter_bash",
        "c": "tree_sitter_c",
        "cpp": "tree_sitter_cpp",
        "csharp": "tree_sitter_c_sharp",
        "cs": "tree_sitter_c_sharp",
        "css": "tree_sitter_css",
        "go": "tree_sitter_go",
        "html": "tree_sitter_html",
        "java": "tree_sitter_java",
        "javascript": "tree_sitter_javascript",
        "json": "tree_sitter_json",
        "kotlin": "tree_sitter_kotlin",
        "markdown": "tree_sitter_markdown",
        "php": "tree_sitter_php",
        "python": "tree_sitter_python",
        "ruby": "tree_sitter_ruby",
        "rust": "tree_sitter_rust",
        "scala": "tree_sitter_scala",
        "sql": "tree_sitter_sql",
        "swift": "tree_sitter_swift",
        "tsx": "tree_sitter_typescript",
        "typescript": "tree_sitter_typescript",
        "yaml": "tree_sitter_yaml",
        "yml": "tree_sitter_yaml",
        "jsonc": "tree_sitter_json",
        "json5": "tree_sitter_json",
    }

    TYPESCRIPT_DIALECTS = {"typescript": "typescript", "tsx": "tsx"}

    EXTENSION_TO_LANGUAGE: dict[str, str] = {
        ".py": "python", ".pyw": "python", ".pyi": "python",
        ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
        ".ts": "typescript", ".mts": "typescript", ".cts": "typescript",
        ".tsx": "tsx", ".jsx": "javascript",
        ".java": "java",
        ".c": "c", ".h": "c",
        ".cpp": "cpp", ".cxx": "cpp", ".cc": "cpp", ".hpp": "cpp", ".hxx": "cpp",
        ".cs": "csharp",
        ".css": "css",
        ".go": "go",
        ".html": "html", ".htm": "html",
        ".json": "json", ".jsonc": "jsonc", ".json5": "json5",
        ".kt": "kotlin", ".kts": "kotlin",
        ".md": "markdown", ".markdown": "markdown",
        ".php": "php",
        ".rb": "ruby",
        ".rs": "rust",
        ".scala": "scala", ".sc": "scala",
        ".sql": "sql",
        ".swift": "swift",
        ".sh": "bash", ".bash": "bash", ".zsh": "bash",
        ".yaml": "yaml", ".yml": "yaml",
        ".toml": "toml",
    }

    @classmethod
    def detect_language(cls, file_path: str) -> str | None:
        """Detect language from filename or file extension."""
        name = Path(file_path).name.lower()
        if name == "dockerfile":
            return "dockerfile"
        if name == "makefile":
            return "makefile"
        ext = Path(file_path).suffix.lower()
        return cls.EXTENSION_TO_LANGUAGE.get(ext)

    @property
    def SUPPORTED_LANGUAGES(self) -> list[str]:
        return list(self.LANGUAGE_MODULES.keys())

    def __init__(self) -> None:
        self._loaded_languages: dict[str, Language] = {}
        self._loaded_modules: dict[str, Any] = {}
        self._availability_cache: dict[str, bool] = {}
        self._parser_cache: dict[str, Parser] = {}
        self._unavailable_languages: set[str] = set()

    def is_language_available(self, language: str) -> bool:
        if language in self._unavailable_languages:
            return False

        if language in self._availability_cache:
            return self._availability_cache[language]

        if not TREE_SITTER_AVAILABLE:
            self._availability_cache[language] = False
            self._unavailable_languages.add(language)
            return False

        module_name = self.LANGUAGE_MODULES.get(language)
        if not module_name:
            self._availability_cache[language] = False
            self._unavailable_languages.add(language)
            return False

        try:
            importlib.import_module(module_name)
            self._availability_cache[language] = True
            return True
        except ImportError:
            self._availability_cache[language] = False
            self._unavailable_languages.add(language)
            return False

    def load_language(self, language: str) -> Any | None:
        """Load and return a tree-sitter Language object for the specified language"""
        if not TREE_SITTER_AVAILABLE:
            log_warning("Tree-sitter is not available")
            return None

        if language in self._loaded_languages:
            return self._loaded_languages[language]

        if not self.is_language_available(language):
            return None

        try:
            module_name = self.LANGUAGE_MODULES[language]

            if module_name not in self._loaded_modules:
                self._loaded_modules[module_name] = importlib.import_module(module_name)

            module = self._loaded_modules[module_name]

            # TypeScript special handling
            if language in self.TYPESCRIPT_DIALECTS:
                dialect = self.TYPESCRIPT_DIALECTS[language]
                if hasattr(module, "language_typescript") and dialect == "typescript":
                    language_func = module.language_typescript
                elif hasattr(module, "language_tsx") and dialect == "tsx":
                    language_func = module.language_tsx
                elif hasattr(module, "language"):
                    language_func = module.language
                else:
                    return None
            else:
                if hasattr(module, "language"):
                    language_func = module.language
                elif hasattr(module, f"language_{language}"):
                    language_func = getattr(module, f"language_{language}")
                else:
                    return None

            caps_or_lang = language_func()

            if hasattr(caps_or_lang, "__class__") and "Language" in str(
                type(caps_or_lang)
            ):
                tree_sitter_language = caps_or_lang
            else:
                try:
                    tree_sitter_language = tree_sitter.Language(caps_or_lang)
                except Exception as e:
                    log_warning(f"Failed to create Language object for {language}: {e}")
                    return None

            self._loaded_languages[language] = tree_sitter_language
            return tree_sitter_language

        except (ImportError, AttributeError, Exception) as e:
            log_warning(f"Failed to load language '{language}': {e}")
            self._unavailable_languages.add(language)
            return None

    def create_parser_safely(self, language: str) -> Optional["Parser"]:
        """Create a parser for the specified language with error handling"""
        if not TREE_SITTER_AVAILABLE:
            log_warning("Tree-sitter is not available")
            return None

        if language in self._parser_cache:
            return self._parser_cache[language]

        tree_sitter_language = self.load_language(language)
        if tree_sitter_language is None:
            return None

        try:
            parser = tree_sitter.Parser()

            if not hasattr(tree_sitter_language, "__class__") or "Language" not in str(
                type(tree_sitter_language)
            ):
                log_warning(
                    f"Invalid language object for {language}: {type(tree_sitter_language)}"
                )
                return None

            if hasattr(parser, "set_language"):
                parser.set_language(tree_sitter_language)
            elif hasattr(parser, "language"):
                parser.language = tree_sitter_language
            else:
                try:
                    parser = tree_sitter.Parser(tree_sitter_language)
                except Exception as e:
                    log_warning(
                        f"Failed to create parser with language constructor for {language}: {e}"
                    )
                    return None

            self._parser_cache[language] = parser
            return parser
        except Exception as e:
            log_warning(f"Failed to create parser for '{language}': {e}")
            return None

    def create_parser(self, language: str) -> Optional["Parser"]:
        """Create a parser for the specified language (alias for create_parser_safely)"""
        return self.create_parser_safely(language)

    def get_supported_languages(self) -> list[str]:
        return [
            lang
            for lang in self.LANGUAGE_MODULES.keys()
            if lang not in self._unavailable_languages
            and self.is_language_available(lang)
        ]

    def clear_cache(self) -> None:
        self._loaded_languages.clear()
        self._loaded_modules.clear()
        self._availability_cache.clear()
        self._parser_cache.clear()
        self._unavailable_languages.clear()


_loader_instance = None
_loader_instance_lock = threading.Lock()


def get_loader() -> "LanguageLoader":
    """Get singleton loader instance"""
    global _loader_instance
    with _loader_instance_lock:
        if _loader_instance is None:
            _loader_instance = LanguageLoader()
        return _loader_instance


loader = get_loader()


def check_language_availability(language: str) -> bool:
    return get_loader().is_language_available(language)


def create_parser_safely(language: str) -> Optional["Parser"]:
    return get_loader().create_parser_safely(language)


def load_language(language: str) -> Optional["Language"]:
    return get_loader().load_language(language)


def detect_language(file_path: str) -> str | None:
    """Detect language from file extension."""
    return LanguageLoader.detect_language(file_path)
