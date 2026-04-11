"""
Graph Traversal — query the dependency graph.
"""

from __future__ import annotations

from collections import deque

from .models import DependencyGraph


def get_dependencies(graph: DependencyGraph, file_path: str) -> list[str]:
    """What does this file import?"""
    return graph.adjacency.get(file_path, [])


def get_dependents(graph: DependencyGraph, file_path: str) -> list[str]:
    """Who imports this file?"""
    return graph.reverse.get(file_path, [])


def trace_path(
    graph: DependencyGraph,
    source: str,
    target: str,
) -> list[str] | None:
    """
    Find the shortest import chain from source to target.

    Returns:
        List of files forming the path, or None if no path exists.
    """
    if source not in graph.adjacency or target not in graph.adjacency:
        return None

    if source == target:
        return [source]

    # BFS
    visited: set[str] = {source}
    queue: deque[list[str]] = deque([[source]])

    while queue:
        path = queue.popleft()
        current = path[-1]

        for neighbor in graph.adjacency.get(current, []):
            if neighbor == target:
                return path + [neighbor]
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(path + [neighbor])

    return None


def get_all_reachable(graph: DependencyGraph, file_path: str) -> list[str]:
    """Get all files reachable from this file (transitive dependencies)."""
    visited: set[str] = set()
    queue: deque[str] = deque([file_path])

    while queue:
        current = queue.popleft()
        if current in visited:
            continue
        visited.add(current)
        for neighbor in graph.adjacency.get(current, []):
            if neighbor not in visited:
                queue.append(neighbor)

    visited.discard(file_path)
    return list(visited)


def get_all_dependents(graph: DependencyGraph, file_path: str) -> list[str]:
    """Get all files that transitively depend on this file."""
    visited: set[str] = set()
    queue: deque[str] = deque([file_path])

    while queue:
        current = queue.popleft()
        if current in visited:
            continue
        visited.add(current)
        for dependent in graph.reverse.get(current, []):
            if dependent not in visited:
                queue.append(dependent)

    visited.discard(file_path)
    return list(visited)
