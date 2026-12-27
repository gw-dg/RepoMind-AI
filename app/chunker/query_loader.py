#!/usr/bin/env python3
"""
Dynamic query loader for language-specific Tree-sitter queries.
Optimized with enhanced caching and lazy loading for better performance.
"""

import importlib
import threading

from .utils import log_error


class QueryLoader:
    """Load and manage language-specific Tree-sitter queries with optimizations."""

    _PREDEFINED_QUERIES: dict[str, dict[str, str]] = {
        "java": {
            "class": "(class_declaration) @class",
            "interface": "(interface_declaration) @interface",
            "method": "(method_declaration) @method",
            "constructor": "(constructor_declaration) @constructor",
            "field": "(field_declaration) @field",
            "import": "(import_declaration) @import",
            "package": "(package_declaration) @package",
            "annotation": "(annotation) @annotation",
            "method_name": "(method_declaration name: (identifier) @method.name)",
            "class_name": "(class_declaration name: (identifier) @class.name)",
            "method_invocations": "(method_invocation name: (identifier) @invocation.name)",
            "class_with_body": "(class_declaration name: (identifier) @class.name body: (class_body) @class.body)",
            "method_with_body": "(method_declaration name: (identifier) @method.name body: (block) @method.body)",
        }
    }

    _QUERY_DESCRIPTIONS: dict[str, str] = {
        "class": "Extract class declarations",
        "interface": "Extract interface declarations",
        "method": "Extract method declarations",
        "constructor": "Extract constructor declarations",
        "field": "Extract field declarations",
        "import": "Extract import statements",
        "package": "Extract package declarations",
        "annotation": "Extract annotations",
        "method_name": "Extract method names only",
        "class_name": "Extract class names only",
        "method_invocations": "Extract method invocations",
        "class_with_body": "Extract class declarations with body",
        "method_with_body": "Extract method declarations with body",
    }

    def __init__(self) -> None:
        self._loaded_queries: dict[str, dict] = {}
        self._query_modules: dict[str, object] = {}
        self._failed_languages: set[str] = set()

    def load_language_queries(self, language: str) -> dict:
        """Load queries for a specific language with optimized caching."""
        if not language or language == "None" or language.strip() == "":
            return {}

        language = language.strip().lower()
        if language == "tsx":
            language = "typescript"

        if language in self._failed_languages:
            return {}

        if language in self._loaded_queries:
            return self._loaded_queries[language]

        queries = self._PREDEFINED_QUERIES.get(language, {}).copy()

        try:
            module_name = f"app.chunker.queries.{language}"
            module = importlib.import_module(module_name)

            if hasattr(module, "get_all_queries"):
                queries.update(module.get_all_queries())
            elif hasattr(module, "ALL_QUERIES"):
                queries.update(module.ALL_QUERIES)
            else:
                for attr_name in dir(module):
                    if not attr_name.startswith("_"):
                        attr_value = getattr(module, attr_name)
                        if isinstance(attr_value, str):
                            queries[attr_name] = attr_value
                        elif isinstance(attr_value, dict):
                            queries.update(attr_value)

            self._loaded_queries[language] = queries
            self._query_modules[language] = module
            return queries

        except ImportError:
            self._loaded_queries[language] = queries
            return queries
        except Exception as e:
            log_error(f"Error loading dynamic queries for '{language}': {e}")
            self._failed_languages.add(language)
            self._loaded_queries[language] = {}
            return {}

    def get_query(self, language: str, query_name: str) -> str | None:
        """Get a specific query for a language with optimized lookup."""
        if not language or language == "None" or language.strip() == "":
            return None

        queries = self.load_language_queries(language)

        if query_name in queries:
            query_info = queries[query_name]
            if isinstance(query_info, dict) and "query" in query_info:
                return str(query_info["query"])
            elif isinstance(query_info, str):
                return query_info

        return None

    def get_query_description(self, language: str, query_name: str) -> str | None:
        """Get description for a specific query."""
        if query_name in self._QUERY_DESCRIPTIONS:
            return self._QUERY_DESCRIPTIONS[query_name]

        queries = self.load_language_queries(language)
        if query_name in queries:
            query_info = queries[query_name]
            if isinstance(query_info, dict) and "description" in query_info:
                return str(query_info["description"])
            return f"Query '{query_name}' for {language}"

        return None

    def list_queries_for_language(self, language: str) -> list[str]:
        """List all available queries for a language."""
        if not language or language == "None" or language.strip() == "":
            return []

        queries = self.load_language_queries(language)
        return list(queries.keys())

    def list_queries(self, language: str) -> list[str]:
        return self.list_queries_for_language(language)

    def list_supported_languages(self) -> list[str]:
        """List all languages that have query modules available."""
        languages = []

        known_languages = [
            "java",
            "javascript",
            "typescript",
            "python",
            "sql",
            "c",
            "cpp",
            "rust",
            "go",
            "markdown",
            "ruby",
            "php",
            "kotlin",
            "csharp",
            "css",
            "html",
            "yaml",
        ]

        for language in known_languages:
            if language not in self._failed_languages:
                try:
                    module_name = f"app.chunker.queries.{language}"
                    importlib.import_module(module_name)
                    languages.append(language)
                except ImportError:
                    self._failed_languages.add(language)

        return languages

    def get_common_queries(self) -> list[str]:
        """Get commonly used queries across languages."""
        return ["functions", "classes", "variables", "imports"]

    def get_all_queries_for_language(self, language: str) -> dict[str, tuple[str, str]]:
        """Get all query information for a language including metadata."""
        queries = self.load_language_queries(language)
        result = {}

        for name, query_info in queries.items():
            if isinstance(query_info, dict):
                query_string = query_info.get("query", "")
                description = query_info.get(
                    "description", f"Query '{name}' for {language}"
                )
                result[name] = (query_string, description)
            elif isinstance(query_info, str):
                result[name] = (query_info, f"Query '{name}' for {language}")

        return result

    def refresh_cache(self) -> None:
        self._loaded_queries.clear()
        self._query_modules.clear()
        self._failed_languages.clear()

    def is_language_supported(self, language: str) -> bool:
        if language in self._failed_languages:
            return False
        return language in self.list_supported_languages()

    def preload_languages(self, languages: list[str]) -> dict[str, bool]:
        results = {}
        for language in languages:
            try:
                queries = self.load_language_queries(language)
                results[language] = len(queries) > 0
            except Exception:
                results[language] = False
        return results


_query_loader_instance = None
_query_loader_instance_lock = threading.Lock()


def get_query_loader() -> QueryLoader:
    """Get singleton query loader instance."""
    global _query_loader_instance
    with _query_loader_instance_lock:
        if _query_loader_instance is None:
            _query_loader_instance = QueryLoader()
        return _query_loader_instance


query_loader = get_query_loader()


def get_query(language: str, query_name: str) -> str | None:
    return get_query_loader().get_query(language, query_name)


def list_queries(language: str) -> list[str]:
    return get_query_loader().list_queries_for_language(language)


def list_supported_languages() -> list[str]:
    return get_query_loader().list_supported_languages()


def is_language_supported(language: str) -> bool:
    return get_query_loader().is_language_supported(language)
