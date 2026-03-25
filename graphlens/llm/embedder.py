"""
graphlens/llm/embedder.py

RAG (Retrieval-Augmented Generation) layer for GraphLens.

Takes all function metadata from the call graph and stores it as vector
embeddings in ChromaDB so that we can retrieve only the relevant subgraph
for any natural-language query — instead of dumping the entire graph into
the LLM prompt.

Usage:
    from graphlens.llm.embedder import GraphEmbedder

    embedder = GraphEmbedder()
    embedder.index(call_graph)
    results  = embedder.query("authentication token validation", top_k=5)

    # Feed results directly into LLM context
    context = embedder.build_context(results)

Design decisions:
  - Uses ChromaDB's built-in default embedding function (all-MiniLM-L6-v2)
    so there's zero extra config for the common case.
  - Stores a rich text document per function: qualified name, file, line,
    call relationships, decorators, class membership — everything the LLM
    needs to reason about a subgraph.
  - query() returns RetrievalResult objects that carry the original NodeMeta
    plus the relevance score, so the caller can filter or re-rank.
  - Ephemeral ChromaDB by default (in-memory). Pass persist_directory to
    keep the index across runs for large projects.
"""

from dataclasses import dataclass
from pathlib import Path

import chromadb

from graphlens.core.graph import CallGraph, NodeMeta


# ── Result structures ─────────────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    """One function retrieved by a semantic query."""
    node_id: str
    qualified_name: str
    file_path: str
    lineno: int
    end_lineno: int
    class_name: str | None
    decorators: list[str]
    distance: float            # lower = more relevant (L2 distance)
    document: str              # the indexed text that matched

    @property
    def relevance_score(self) -> float:
        """Convert L2 distance to a 0-1 relevance score (1 = perfect match)."""
        return 1.0 / (1.0 + self.distance)


@dataclass
class QueryResult:
    """Full result of a semantic query against the indexed graph."""
    query: str
    results: list[RetrievalResult]
    total_indexed: int          # how many functions are in the index

    @property
    def top(self) -> RetrievalResult | None:
        """Most relevant result, or None if empty."""
        return self.results[0] if self.results else None


# ── Embedder ──────────────────────────────────────────────────────────────────

class GraphEmbedder:
    """
    Indexes call-graph function metadata into ChromaDB for semantic retrieval.

    Usage:
        embedder = GraphEmbedder()
        embedder.index(call_graph)
        results  = embedder.query("token validation")
    """

    COLLECTION_NAME = "graphlens_functions"

    def __init__(
        self,
        persist_directory: str | None = None,
        collection_name: str | None = None,
    ):
        """
        Args:
            persist_directory: Path for persistent ChromaDB storage.
                               None = ephemeral in-memory store.
            collection_name:   Override the default collection name.
        """
        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
        else:
            self._client = chromadb.EphemeralClient()

        self._collection_name = collection_name or self.COLLECTION_NAME
        self._collection = None
        self._indexed_count = 0
        self._call_graph: CallGraph | None = None

    # ── Indexing ──────────────────────────────────────────────────────────────

    def index(self, call_graph: CallGraph) -> int:
        """
        Index all functions from the call graph into ChromaDB.

        Each function becomes one document containing its structural metadata
        (name, file, calls, callers, decorators, etc.).

        Returns the number of functions indexed.
        Raises ValueError if the call graph has no functions.
        """
        self._call_graph = call_graph
        functions = call_graph.all_functions()

        if not functions:
            raise ValueError(
                "Cannot index an empty call graph (no functions found).")

        # Delete existing collection if it exists, then recreate
        try:
            self._client.delete_collection(self._collection_name)
        except Exception:  # nosec B110
            pass

        self._collection = self._client.create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "l2"},  # L2 distance (default)
        )

        ids = []
        documents = []
        metadatas = []

        for node_id in functions:
            meta = call_graph.get_node_meta(node_id)
            if meta is None:
                continue

            doc = _build_document(node_id, meta, call_graph)
            meta_dict = _build_metadata(node_id, meta, call_graph)

            ids.append(node_id)
            documents.append(doc)
            metadatas.append(meta_dict)

        if not ids:
            raise ValueError(
                "No valid functions to index (all metadata was None).")

        self._collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

        self._indexed_count = len(ids)
        return self._indexed_count

    # ── Querying ──────────────────────────────────────────────────────────────

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        max_distance: float | None = None,
    ) -> QueryResult:
        """
        Retrieve the most relevant functions for a natural-language query.

        Args:
            query_text:    The search query (e.g. "authentication flow").
            top_k:         Maximum number of results to return.
            max_distance:  Optional filter — discard results farther than this
                           L2 distance. None = return all top_k results.

        Returns:
            QueryResult with ranked RetrievalResults.

        Raises:
            RuntimeError if index() hasn't been called yet.
        """
        if self._collection is None:
            raise RuntimeError(
                "No index available. Call index(call_graph) before querying."
            )

        if not query_text or not query_text.strip():
            raise ValueError("Query text must be a non-empty string.")

        # Clamp top_k to available documents
        effective_k = min(top_k, self._indexed_count)
        if effective_k <= 0:
            return QueryResult(query=query_text, results=[], total_indexed=self._indexed_count)

        raw = self._collection.query(
            query_texts=[query_text],
            n_results=effective_k,
        )

        results = []
        if raw["ids"] and raw["ids"][0]:
            for i, node_id in enumerate(raw["ids"][0]):
                distance = raw["distances"][0][i] if raw["distances"] else 0.0
                document = raw["documents"][0][i] if raw["documents"] else ""
                meta_dict = raw["metadatas"][0][i] if raw["metadatas"] else {}

                if max_distance is not None and distance > max_distance:
                    continue

                results.append(RetrievalResult(
                    node_id=node_id,
                    qualified_name=meta_dict.get("qualified_name", ""),
                    file_path=meta_dict.get("file_path", ""),
                    lineno=meta_dict.get("lineno", 0),
                    end_lineno=meta_dict.get("end_lineno", 0),
                    class_name=meta_dict.get("class_name") or None,
                    decorators=meta_dict.get("decorators", "").split(
                        ",") if meta_dict.get("decorators") else [],
                    distance=distance,
                    document=document,
                ))

        return QueryResult(
            query=query_text,
            results=results,
            total_indexed=self._indexed_count,
        )

    # ── Single-node lookup ────────────────────────────────────────────────────

    def get_by_id(self, node_id: str) -> RetrievalResult | None:
        """
        Fetch a single indexed function by its exact node_id.
        Returns None if not found or if index() hasn't been called.
        """
        if self._collection is None:
            return None
        try:
            raw = self._collection.get(
                ids=[node_id],
                include=["metadatas", "documents"],
            )
            if not raw["ids"]:
                return None
            meta_dict = raw["metadatas"][0]
            document = raw["documents"][0] if raw["documents"] else ""
            return RetrievalResult(
                node_id=node_id,
                qualified_name=meta_dict.get("qualified_name", ""),
                file_path=meta_dict.get("file_path", ""),
                lineno=meta_dict.get("lineno", 0),
                end_lineno=meta_dict.get("end_lineno", 0),
                class_name=meta_dict.get("class_name") or None,
                decorators=meta_dict.get("decorators", "").split(
                    ",") if meta_dict.get("decorators") else [],
                distance=0.0,
                document=document,
            )
        except Exception:
            return None

    def get_by_ids(self, node_ids: list[str]) -> list[RetrievalResult]:
        """Fetch multiple indexed functions by node_id. Skips missing IDs."""
        return [r for nid in node_ids if (r := self.get_by_id(nid)) is not None]

    # ── Context builder ───────────────────────────────────────────────────────

    def build_context(self, query_result: QueryResult) -> str:
        """
        Builds a compact text context from retrieval results,
        ready to inject into the LLM prompt.

        This replaces dumping the entire call graph — only the
        semantically relevant subgraph is included.
        """
        if not query_result.results:
            return "(No relevant functions found for the query.)"

        lines = [
            "=== GRAPHLENS RAG CONTEXT ===",
            f"Query: {query_result.query}",
            f"Retrieved: {len(query_result.results)} of {query_result.total_indexed} indexed functions",
            "",
        ]

        for i, r in enumerate(query_result.results, 1):
            lines.append(
                f"─── [{i}] {r.qualified_name} (relevance {r.relevance_score:.2f}) ───")
            lines.append(r.document)
            lines.append("")

        lines.append("=== END RAG CONTEXT ===")
        return "\n".join(lines)

    # ── Introspection ─────────────────────────────────────────────────────────

    @property
    def indexed_count(self) -> int:
        """Number of functions currently indexed."""
        return self._indexed_count

    @property
    def is_indexed(self) -> bool:
        """Whether index() has been called successfully."""
        return self._collection is not None and self._indexed_count > 0

    def get_all_indexed_ids(self) -> list[str]:
        """Return all node_ids in the index."""
        if self._collection is None:
            return []
        result = self._collection.get()
        return result["ids"] if result["ids"] else []


# ── Document builders ─────────────────────────────────────────────────────────

def _build_document(node_id: str, meta: NodeMeta, cg: CallGraph) -> str:
    """
    Build a rich text document for a single function.

    This is what gets embedded — it needs to contain enough semantic
    information that queries like "authentication" or "database connection"
    will match the right functions.
    """
    parts = [f"Function: {meta.qualified_name}"]
    parts.append(
        f"File: {Path(meta.file_path).name}, line {meta.lineno}-{meta.end_lineno}")

    if meta.class_name:
        parts.append(f"Class: {meta.class_name}")

    if meta.decorators:
        parts.append(f"Decorators: {', '.join(meta.decorators)}")

    # Direct callees (what this function calls)
    callees = cg.direct_callees(node_id)
    callee_names = []
    for c in callees:
        c_meta = cg.get_node_meta(c)
        if c_meta:
            callee_names.append(c_meta.qualified_name)
        elif c.startswith("unresolved::"):
            callee_names.append(c.removeprefix("unresolved::"))

    if callee_names:
        parts.append(f"Calls: {', '.join(callee_names)}")

    # Direct callers (who calls this function)
    callers = cg.direct_callers(node_id)
    caller_names = []
    for c in callers:
        c_meta = cg.get_node_meta(c)
        if c_meta:
            caller_names.append(c_meta.qualified_name)

    if caller_names:
        parts.append(f"Called by: {', '.join(caller_names)}")

    return "\n".join(parts)


def _build_metadata(node_id: str, meta: NodeMeta, cg: CallGraph) -> dict:
    """
    Build the ChromaDB metadata dict for a function node.
    ChromaDB metadata values must be str, int, float, or bool.
    """
    callee_ids = cg.direct_callees(node_id)
    caller_ids = cg.direct_callers(node_id)

    return {
        "qualified_name": meta.qualified_name,
        "file_path": meta.file_path,
        "lineno": meta.lineno,
        "end_lineno": meta.end_lineno,
        "class_name": meta.class_name or "",
        "decorators": ",".join(meta.decorators) if meta.decorators else "",
        "num_callees": len(callee_ids),
        "num_callers": len(caller_ids),
    }
