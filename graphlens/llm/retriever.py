"""
graphlens/llm/retriever.py

Retrieves the most relevant function documents from ChromaDB
for a given query, then formats them as structured LLM context.

Two retrieval strategies:

  1. SemanticRetriever  — pure vector similarity search via GraphEmbedder
  2. HybridRetriever    — combines semantic search with graph neighbourhood
                          (always includes direct callers/callees of the target
                          regardless of their similarity score)

The HybridRetriever is the default for the agentic workflow because
it guarantees structurally critical functions are never dropped.

Usage:
    retriever = HybridRetriever(embedder, call_graph)
    query     = build_rag_query(impact_report)
    result    = retriever.retrieve(
                    query=query,
                    target_node_id="auth.py::validate_token",
                    top_k=8,
                )
    context   = result.to_llm_context(impact_report)
"""

from dataclasses import dataclass, field

from graphlens.core.graph import CallGraph
from graphlens.core.analyzer import ImpactReport
from graphlens.llm.embedder import GraphEmbedder, RetrievalResult as EmbedderResult


# ── Result structures ─────────────────────────────────────────────────────────

@dataclass
class RetrievedFunction:
    """One function retrieved from the vector store."""
    node_id:          str
    qualified_name:   str
    file_path:        str
    lineno:           int
    role:             str        # "entry-point" | "leaf" | "hub" | "internal" | "isolated" | "unknown"
    similarity:       float      # 0–1, higher = more relevant
    retrieval_reason: str        # "semantic" | "graph-neighbour" | "target"


@dataclass
class RetrievalResult:
    """
    Full retrieval result for one query.
    This is what gets injected into the LLM prompt.
    """
    query:          str
    target_node_id: str
    retrieved:      list[RetrievedFunction]
    total_in_store: int          # how many functions are in the collection
    strategy:       str          # "semantic" | "hybrid"

    def to_llm_context(self, impact_report: ImpactReport) -> str:
        """
        Combines the ImpactReport's deterministic facts with the
        retrieved function context into a single prompt-ready string.
        """
        lines = [
            "=== GRAPHLENS RETRIEVAL-AUGMENTED CONTEXT ===",
            "",
            "--- DETERMINISTIC IMPACT REPORT ---",
            impact_report.to_llm_context(),
            "",
            "--- RETRIEVED RELEVANT FUNCTIONS ---",
            f"Query: {self.query}",
            f"Strategy: {self.strategy}  |  "
            f"Retrieved {len(self.retrieved)} of {self.total_in_store} functions",
            "",
        ]

        for fn in self.retrieved:
            lines.append(
                f"[{fn.retrieval_reason}]  {fn.qualified_name}"
                f"  ({fn.file_path}:{fn.lineno})"
                f"  role={fn.role}"
                f"  similarity={fn.similarity:.3f}"
            )

        lines.append("")
        lines.append("=== END OF CONTEXT ===")
        return "\n".join(lines)


# ── Semantic retriever ────────────────────────────────────────────────────────

class SemanticRetriever:
    """
    Pure vector similarity retrieval via GraphEmbedder.query().

    Good for:   open-ended queries, broad exploration.
    Limitation: may miss structurally critical functions if their
                embedding similarity is low.
    """

    def __init__(self, embedder: GraphEmbedder):
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        target_node_id: str | None = None,
    ) -> RetrievalResult:
        """
        Retrieve top_k most similar functions for the query.

        If target_node_id is provided, the target is always included
        in the results regardless of its similarity score.
        """
        if not self.embedder.is_indexed:
            return RetrievalResult(
                query=query,
                target_node_id=target_node_id or "",
                retrieved=[],
                total_in_store=0,
                strategy="semantic",
            )

        # Fetch extra slot in case we need to inject target
        fetch_k = top_k + (1 if target_node_id else 0)
        query_result = self.embedder.query(query, top_k=fetch_k)

        retrieved = [
            _embedder_to_retrieved(r, reason="semantic")
            for r in query_result.results
        ]

        # Inject target at position 0 if not already present
        if target_node_id:
            retrieved = _ensure_target_included(
                retrieved, target_node_id, self.embedder
            )

        return RetrievalResult(
            query=query,
            target_node_id=target_node_id or "",
            retrieved=retrieved[:top_k],
            total_in_store=query_result.total_indexed,
            strategy="semantic",
        )


# ── Hybrid retriever ──────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Hybrid retrieval: semantic search + graph neighbourhood guarantee.

    Always includes:
      - The target function itself
      - All direct callers of the target  (from the graph)
      - All direct callees of the target  (from the graph)

    Remaining slots are filled with top semantic matches.
    """

    def __init__(self, embedder: GraphEmbedder, call_graph: CallGraph):
        self.embedder = embedder
        self.call_graph = call_graph
        self._semantic = SemanticRetriever(embedder)

    def retrieve(
        self,
        query: str,
        target_node_id: str,
        top_k: int = 8,
    ) -> RetrievalResult:
        """
        Retrieve top_k functions using hybrid strategy.

        Slots:
          - 1 slot:    target function (always)
          - up to N:   direct callers + callees (graph neighbourhood)
          - remaining: top semantic matches not already included
        """
        if not self.embedder.is_indexed:
            return RetrievalResult(
                query=query,
                target_node_id=target_node_id,
                retrieved=[],
                total_in_store=0,
                strategy="hybrid",
            )

        seen_ids: set[str] = set()
        result: list[RetrievedFunction] = []

        # ── 1. Always include the target ──────────────────────────────
        target = self.embedder.get_by_id(target_node_id)
        if target:
            result.append(_embedder_to_retrieved(
                target, reason="target", call_graph=self.call_graph
            ))
            seen_ids.add(target_node_id)

        # ── 2. Include direct graph neighbours ────────────────────────
        neighbour_ids = (
            self.call_graph.direct_callers(target_node_id) +
            self.call_graph.direct_callees(target_node_id)
        )
        for nid in neighbour_ids:
            if nid in seen_ids or nid.startswith("unresolved::"):
                continue
            fn = self.embedder.get_by_id(nid)
            if fn:
                result.append(_embedder_to_retrieved(
                    fn, reason="graph-neighbour", call_graph=self.call_graph
                ))
                seen_ids.add(nid)

        # ── 3. Fill remaining slots with semantic results ─────────────
        remaining = top_k - len(result)
        if remaining > 0:
            semantic = self._semantic.retrieve(query=query, top_k=top_k)
            for fn in semantic.retrieved:
                if fn.node_id not in seen_ids and len(result) < top_k:
                    fn.role = _determine_role(fn.node_id, self.call_graph)
                    result.append(fn)
                    seen_ids.add(fn.node_id)

        return RetrievalResult(
            query=query,
            target_node_id=target_node_id,
            retrieved=result[:top_k],
            total_in_store=self.embedder.indexed_count,
            strategy="hybrid",
        )


# ── Query builder ─────────────────────────────────────────────────────────────

def build_rag_query(report: ImpactReport) -> str:
    """
    Build a retrieval query string from an ImpactReport.
    Designed to retrieve functions structurally or semantically
    related to the change impact.
    """
    parts = [
        f"impact of changing function {report.target_name}",
        f"callers and dependencies of {report.target_name}",
    ]
    if report.risk_level.value in ("HIGH", "CRITICAL"):
        parts.append(f"high risk change propagation {report.target_name}")
    if report.in_cycle:
        parts.append(f"recursive cycle involving {report.target_name}")

    return " | ".join(parts)


# ── Private helpers ───────────────────────────────────────────────────────────

def _embedder_to_retrieved(
    r: EmbedderResult,
    reason: str,
    call_graph: CallGraph | None = None,
) -> RetrievedFunction:
    """Convert an embedder RetrievalResult to a retriever RetrievedFunction."""
    return RetrievedFunction(
        node_id=r.node_id,
        qualified_name=r.qualified_name,
        file_path=r.file_path,
        lineno=r.lineno,
        role=_determine_role(r.node_id, call_graph),
        similarity=r.relevance_score,
        retrieval_reason=reason,
    )


def _determine_role(node_id: str, call_graph: CallGraph | None = None) -> str:
    """
    Determine the structural role of a function in the call graph.
    Returns: "entry-point", "leaf", "hub", "internal", "isolated", or "unknown".
    """
    if call_graph is None or node_id not in call_graph.G:
        return "unknown"

    callers = [c for c in call_graph.direct_callers(node_id)
               if not c.startswith("unresolved::")]
    callees = [c for c in call_graph.direct_callees(node_id)
               if not c.startswith("unresolved::")]

    if not callers and not callees:
        return "isolated"
    if not callers:
        return "entry-point"
    if not callees:
        return "leaf"
    if len(callers) >= 3 or len(callees) >= 3:
        return "hub"
    return "internal"


def _ensure_target_included(
    retrieved: list[RetrievedFunction],
    target_node_id: str,
    embedder: GraphEmbedder,
) -> list[RetrievedFunction]:
    """Ensure target is at position 0. Moves it if already present, injects if not."""
    # Check if already present — if so, move to front
    for i, fn in enumerate(retrieved):
        if fn.node_id == target_node_id:
            if i == 0:
                return retrieved
            fn.retrieval_reason = "target"
            return [fn] + retrieved[:i] + retrieved[i + 1:]

    # Not present — fetch and prepend
    target = embedder.get_by_id(target_node_id)
    if target:
        target_fn = _embedder_to_retrieved(target, reason="target")
        return [target_fn] + retrieved
    return retrieved
