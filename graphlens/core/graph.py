"""
graphlens/core/graph.py

Builds a directed call graph from one or more ParseResult objects.

Nodes  → functions, identified by a unique node_id: "file_path::qualified_name"
Edges  → directed call relationships: caller → callee

The graph intentionally keeps raw call strings (e.g. "self.validate", "helper")
and resolves them to known node_ids via a best-effort name resolver.
Unresolved calls are stored as "unresolved::<call_name>" so they're never lost.
"""

import networkx as nx
from dataclasses import dataclass, field
from pathlib import Path

from graphlens.core.parser import ParseResult, FunctionInfo


# ── Node / Edge metadata ──────────────────────────────────────────────────────

@dataclass
class NodeMeta:
    """Metadata stored on each graph node."""
    qualified_name: str          # e.g. "MyClass.process"
    file_path: str
    lineno: int
    end_lineno: int
    class_name: str | None
    decorators: list[str] = field(default_factory=list)


@dataclass
class GraphBuildResult:
    """Returned by CallGraphBuilder.build()"""
    graph: nx.DiGraph
    node_count: int
    edge_count: int
    # call names we couldn't map to a known function
    unresolved_calls: list[str]


# ── Builder ───────────────────────────────────────────────────────────────────

class CallGraphBuilder:
    """
    Builds a directed call graph from one or more ParseResult objects.

    Usage — single file:
        builder = CallGraphBuilder()
        result  = builder.add_parse_result(parse_result).build()

    Usage — whole project:
        builder = CallGraphBuilder()
        for pr in parse_results:
            builder.add_parse_result(pr)
        result = builder.build()
    """

    def __init__(self):
        self._parse_results: list[ParseResult] = []

    def add_parse_result(self, result: ParseResult) -> "CallGraphBuilder":
        """Add a parsed file to the builder. Returns self for chaining."""
        if not result.errors:
            self._parse_results.append(result)
        return self

    def build(self) -> GraphBuildResult:
        """
        Construct and return the call graph.
        Can be called multiple times (returns a fresh graph each time).
        """
        G = nx.DiGraph()

        # ── Pass 1: add all known functions as nodes ──────────────────
        # Build a lookup table: short_name → list[node_id]
        # (a short name may exist in multiple files)
        name_index: dict[str, list[str]] = {}

        for pr in self._parse_results:
            for fn in pr.functions:
                node_id = _make_node_id(pr.file_path, fn.qualified_name)
                G.add_node(node_id, meta=NodeMeta(
                    qualified_name=fn.qualified_name,
                    file_path=pr.file_path,
                    lineno=fn.lineno,
                    end_lineno=fn.end_lineno,
                    class_name=fn.class_name,
                    decorators=fn.decorators,
                ))

                # Index by both bare name and qualified name
                for key in _index_keys(fn):
                    name_index.setdefault(key, []).append(node_id)

        # ── Pass 2: add edges ─────────────────────────────────────────
        unresolved: list[str] = []

        for pr in self._parse_results:
            for fn in pr.functions:
                caller_id = _make_node_id(pr.file_path, fn.qualified_name)

                for raw_call in fn.calls:
                    callee_id = _resolve_call(
                        raw_call=raw_call,
                        caller_file=pr.file_path,
                        name_index=name_index,
                    )

                    if callee_id is None:
                        # Keep as an unresolved stub node so edges aren't lost
                        callee_id = f"unresolved::{raw_call}"
                        if callee_id not in G:
                            G.add_node(callee_id, meta=None)
                        unresolved.append(raw_call)

                    # Avoid duplicate edges (multiple calls to the same target)
                    if not G.has_edge(caller_id, callee_id):
                        G.add_edge(caller_id, callee_id, call_name=raw_call)

        return GraphBuildResult(
            graph=G,
            node_count=G.number_of_nodes(),
            edge_count=G.number_of_edges(),
            unresolved_calls=list(set(unresolved)),
        )


# ── Graph query helpers ───────────────────────────────────────────────────────

class CallGraph:
    """
    Wraps a built nx.DiGraph and provides clean query methods
    for impact analysis (used by analyzer.py in the next step).
    """

    def __init__(self, build_result: GraphBuildResult):
        self.G = build_result.graph
        self.unresolved_calls = build_result.unresolved_calls

    # ── Basic lookups ─────────────────────────────────────────────────

    def get_node_meta(self, node_id: str) -> NodeMeta | None:
        data = self.G.nodes.get(node_id)
        return data["meta"] if data else None

    def all_functions(self) -> list[str]:
        """Return node_ids of all known (non-unresolved) functions."""
        return [n for n in self.G.nodes if not n.startswith("unresolved::")]

    def find_node(self, name: str) -> list[str]:
        """
        Find node_ids whose qualified_name contains `name`.
        Case-insensitive. Returns all matches.
        """
        name_lower = name.lower()
        results = []
        for node_id in self.all_functions():
            meta = self.get_node_meta(node_id)
            if meta and name_lower in meta.qualified_name.lower():
                results.append(node_id)
        return results

    # ── Direct relationships ──────────────────────────────────────────

    def direct_callees(self, node_id: str) -> list[str]:
        """Functions that node_id directly calls."""
        return list(self.G.successors(node_id))

    def direct_callers(self, node_id: str) -> list[str]:
        """Functions that directly call node_id."""
        return list(self.G.predecessors(node_id))

    # ── Transitive reachability ───────────────────────────────────────

    def transitive_callers(self, node_id: str, max_depth: int = 5) -> dict[str, int]:
        """
        All functions that can reach node_id (directly or transitively),
        mapped to the shortest path length (hop count).

        Uses BFS on the *reversed* graph so we traverse callers upward.
        max_depth limits how many hops to follow (prevents huge graphs).

        Returns: {node_id: depth}  — does NOT include the target itself.
        """
        reverse_G = self.G.reverse(copy=False)
        return _bfs_with_depth(reverse_G, node_id, max_depth)

    def transitive_callees(self, node_id: str, max_depth: int = 5) -> dict[str, int]:
        """
        All functions reachable from node_id (directly or transitively),
        mapped to the shortest path length.

        Returns: {node_id: depth}  — does NOT include the source itself.
        """
        return _bfs_with_depth(self.G, node_id, max_depth)

    # ── Graph properties ──────────────────────────────────────────────

    def has_cycles(self) -> bool:
        return not nx.is_directed_acyclic_graph(self.G)

    def cycles(self) -> list[list[str]]:
        """Return all simple cycles in the graph (can be slow on large graphs)."""
        try:
            return list(nx.simple_cycles(self.G))
        except Exception:
            return []

    def stats(self) -> dict:
        return {
            "total_nodes": self.G.number_of_nodes(),
            "known_functions": len(self.all_functions()),
            "total_edges": self.G.number_of_edges(),
            "unresolved_calls": len(self.unresolved_calls),
            "has_cycles": self.has_cycles(),
        }


# ── Private helpers ───────────────────────────────────────────────────────────

def _make_node_id(file_path: str, qualified_name: str) -> str:
    """
    Stable, unique identifier for a function node.
    Format: "relative/path/to/file.py::ClassName.method_name"
    """
    # Use just the filename stem for readability in small projects
    stem = Path(file_path).name
    return f"{stem}::{qualified_name}"


def _index_keys(fn: FunctionInfo) -> list[str]:
    """
    All the names under which this function should be findable
    in the name index. Includes bare name AND qualified name.
    """
    keys = [fn.name, fn.qualified_name]
    # Also index "method" part alone for "Class.method" → "method"
    if fn.class_name and "." in fn.qualified_name:
        keys.append(fn.qualified_name.split(".")[-1])
    return list(set(keys))


def _resolve_call(
    raw_call: str,
    caller_file: str,
    name_index: dict[str, list[str]],
) -> str | None:
    """
    Best-effort resolution of a raw call string to a known node_id.

    Strategy (in priority order):
    1. Exact match in name_index
    2. Strip leading 'self.' and try again
    3. Take the last segment of a dotted call (e.g. "db.session.query" → "query")
    4. Give up → return None
    """
    # 1. Exact match
    if raw_call in name_index:
        candidates = name_index[raw_call]
        return _prefer_same_file(candidates, caller_file)

    # 2. Strip self. prefix (very common in methods)
    stripped = raw_call.removeprefix("self.")
    if stripped != raw_call and stripped in name_index:
        candidates = name_index[stripped]
        return _prefer_same_file(candidates, caller_file)

    # 3. Last segment of dotted chain
    last = raw_call.split(".")[-1]
    if last and last in name_index:
        candidates = name_index[last]
        return _prefer_same_file(candidates, caller_file)

    return None


def _prefer_same_file(candidates: list[str], caller_file: str) -> str:
    """
    When a name resolves to multiple nodes, prefer the one
    in the same file as the caller. Fall back to the first match.
    """
    stem = Path(caller_file).name
    for c in candidates:
        if c.startswith(stem + "::"):
            return c
    return candidates[0]


def _bfs_with_depth(G: nx.DiGraph, start: str, max_depth: int) -> dict[str, int]:
    """BFS from `start` up to `max_depth` hops. Returns {node: depth}."""
    visited: dict[str, int] = {}
    queue = [(start, 0)]

    while queue:
        node, depth = queue.pop(0)
        if depth >= max_depth:
            continue
        for neighbor in G.successors(node):
            if neighbor not in visited and neighbor != start:
                visited[neighbor] = depth + 1
                queue.append((neighbor, depth + 1))

    return visited
