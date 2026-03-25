"""
graphlens/llm/agent.py

Agentic orchestrator for GraphLens.

Ties together: parser → graph → embedder → retriever → analyzer → explainer
into a single stateful agent that accepts natural-language queries and
returns grounded, RAG-enhanced impact analysis.

The agent handles:
  - Codebase initialization (parse → graph → embed)
  - Natural-language query understanding (target resolution)
  - RAG-enhanced impact analysis
  - Stateful follow-up queries (reuses indexed graph)
  - Scan / graph introspection

Usage:
    agent = GraphLensAgent("src/", mock_llm=True)
    agent.initialize()

    response = agent.analyze("What happens if I change validate_token?")
    print(response.explanation.explanation)

    # Follow-up reuses the indexed state
    response = agent.analyze("What about authenticate?")
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

from graphlens.core.parser import PythonASTParser, ParseResult
from graphlens.core.graph import CallGraphBuilder, CallGraph
from graphlens.core.analyzer import ImpactAnalyzer, ImpactReport
from graphlens.llm.explainer import GeminiExplainer, MockExplainer, ExplanationResult
from graphlens.llm.embedder import GraphEmbedder
from graphlens.llm.retriever import (
    HybridRetriever,
    RetrievalResult as RetrieverResult,
    build_rag_query,
)


# ── Response structure ────────────────────────────────────────────────────────

@dataclass
class AgentResponse:
    """Structured response from the agent."""
    query: str
    action: str                                  # "analyze" | "scan" | "graph" | "error"
    target_node_id: str | None = None
    target_name: str | None = None
    impact_report: ImpactReport | None = None
    explanation: ExplanationResult | None = None
    retrieval: RetrieverResult | None = None
    rag_context: str | None = None
    steps: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


# ── Agent ─────────────────────────────────────────────────────────────────────

class GraphLensAgent:
    """
    Stateful agentic orchestrator for GraphLens.

    Maintains an indexed call graph across queries so follow-up
    questions don't re-parse/re-embed the entire codebase.

    Usage:
        agent = GraphLensAgent("src/", mock_llm=True)
        agent.initialize()
        response = agent.analyze("impact of changing validate_token")
    """

    def __init__(
        self,
        path: str | Path,
        api_key: str | None = None,
        model: str | None = None,
        use_rag: bool = True,
        mock_llm: bool = False,
        max_depth: int = 5,
    ):
        self._path = Path(path)
        self._api_key = api_key
        self._model = model
        self._use_rag = use_rag
        self._mock_llm = mock_llm
        self._max_depth = max_depth

        # State — populated by initialize()
        self._parse_results: list[ParseResult] = []
        self._call_graph: CallGraph | None = None
        self._embedder: GraphEmbedder | None = None
        self._retriever: HybridRetriever | None = None
        self._initialized = False

    # ── Initialization ────────────────────────────────────────────────────────

    def initialize(self) -> dict:
        """
        Parse the codebase, build the call graph, and index embeddings.

        Returns a stats dict with counts of files, functions, edges, etc.
        Raises FileNotFoundError if the path doesn't exist.
        """
        if not self._path.exists():
            raise FileNotFoundError(f"Path not found: {self._path}")

        # 1. Collect Python files
        py_files = _collect_py_files(self._path)
        if not py_files:
            raise ValueError(f"No Python files found at: {self._path}")

        # 2. Parse
        parser = PythonASTParser()
        builder = CallGraphBuilder()
        self._parse_results = []
        parse_errors = []

        for f in py_files:
            result = parser.parse_file(str(f))
            self._parse_results.append(result)
            if result.errors:
                parse_errors.extend(result.errors)
            else:
                builder.add_parse_result(result)

        # 3. Build graph
        build_result = builder.build()
        self._call_graph = CallGraph(build_result)

        # 4. Index into ChromaDB (if RAG enabled)
        if self._use_rag:
            self._embedder = GraphEmbedder()
            try:
                self._embedder.index(self._call_graph)
                self._retriever = HybridRetriever(
                    self._embedder, self._call_graph
                )
            except ValueError:
                # Empty graph — RAG not available
                self._embedder = None
                self._retriever = None

        self._initialized = True

        stats = self._call_graph.stats()
        stats["files_parsed"] = len(py_files)
        stats["parse_errors"] = len(parse_errors)
        stats["rag_indexed"] = (
            self._embedder.indexed_count if self._embedder else 0
        )
        return stats

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    # ── Analysis ──────────────────────────────────────────────────────────────

    def analyze(self, query: str, depth: int | None = None) -> AgentResponse:
        """
        Full RAG-enhanced impact analysis for a natural-language query.

        Pipeline:
          1. Resolve target function from the query
          2. Run deterministic impact analysis
          3. Retrieve relevant context via RAG (if enabled)
          4. Generate LLM explanation (if enabled)

        Returns an AgentResponse with all results.
        """
        t0 = time.time()
        steps: list[str] = []
        analysis_depth = depth or self._max_depth

        if not self._initialized:
            return AgentResponse(
                query=query, action="error",
                error="Agent not initialized. Call initialize() first.",
                elapsed_seconds=time.time() - t0,
            )

        # ── Step 1: Resolve target ────────────────────────────────────
        steps.append("Resolving target function from query...")
        node_id = self._resolve_target(query)

        if node_id is None:
            return AgentResponse(
                query=query, action="error", steps=steps,
                error=(
                    f"Could not resolve a target function from: '{query}'. "
                    f"Available: {self._available_names()[:10]}"
                ),
                elapsed_seconds=time.time() - t0,
            )

        target_meta = self._call_graph.get_node_meta(node_id)
        target_name = target_meta.qualified_name if target_meta else node_id
        steps.append(f"Target resolved: {target_name} ({node_id})")

        # ── Step 2: Impact analysis ───────────────────────────────────
        steps.append("Running impact analysis...")
        analyzer = ImpactAnalyzer(self._call_graph, max_depth=analysis_depth)
        try:
            report = analyzer.analyze_node(node_id)
        except ValueError as e:
            return AgentResponse(
                query=query, action="error", steps=steps,
                target_node_id=node_id, target_name=target_name,
                error=str(e), elapsed_seconds=time.time() - t0,
            )

        steps.append(
            f"Impact: {report.risk_level.value} risk, "
            f"{report.total_affected} affected function(s)"
        )

        # ── Step 3: RAG retrieval ─────────────────────────────────────
        retrieval = None
        rag_context = None

        if self._retriever and self._use_rag:
            steps.append("Retrieving relevant context via RAG...")
            rag_query = build_rag_query(report)
            retrieval = self._retriever.retrieve(
                query=rag_query,
                target_node_id=node_id,
                top_k=8,
            )
            rag_context = retrieval.to_llm_context(report)
            steps.append(
                f"Retrieved {len(retrieval.retrieved)} relevant functions"
            )

        # ── Step 4: LLM explanation ───────────────────────────────────
        explanation = None
        explainer = self._get_explainer()

        if explainer:
            steps.append("Generating LLM explanation...")
            try:
                explanation = explainer.explain(
                    report, rag_context=rag_context)
                steps.append(
                    f"Explanation generated (model: {explanation.model_used})")
            except Exception as e:
                steps.append(f"LLM failed: {e}")

        elapsed = time.time() - t0
        steps.append(f"Done in {elapsed:.2f}s")

        return AgentResponse(
            query=query,
            action="analyze",
            target_node_id=node_id,
            target_name=target_name,
            impact_report=report,
            explanation=explanation,
            retrieval=retrieval,
            rag_context=rag_context,
            steps=steps,
            elapsed_seconds=elapsed,
        )

    # ── Introspection commands ────────────────────────────────────────────────

    def scan(self) -> list[dict]:
        """List all discovered functions. Requires initialization."""
        if not self._initialized:
            return []

        result = []
        for pr in self._parse_results:
            for fn in pr.functions:
                result.append({
                    "file": pr.file_path,
                    "qualified_name": fn.qualified_name,
                    "lineno": fn.lineno,
                    "class": fn.class_name,
                    "calls_count": len(fn.calls),
                })
        return result

    def get_graph(self) -> dict:
        """Return the call graph as an adjacency dict. Requires initialization."""
        if not self._initialized or not self._call_graph:
            return {}

        adjacency = {}
        for node in self._call_graph.all_functions():
            meta = self._call_graph.get_node_meta(node)
            if not meta:
                continue
            callees = [
                self._call_graph.get_node_meta(c).qualified_name
                for c in self._call_graph.direct_callees(node)
                if self._call_graph.get_node_meta(c)
            ]
            adjacency[meta.qualified_name] = callees
        return adjacency

    # ── Private helpers ───────────────────────────────────────────────────────

    def _resolve_target(self, query: str) -> str | None:
        """
        Resolve a natural-language query to a target function node_id.

        Strategy:
          1. Direct name match — check if any word in the query
             matches a known function name (via call_graph.find_node).
          2. Semantic search — embed the query and take the top result
             from the RAG index.
        """
        if not self._call_graph:
            return None

        # 1. Direct match: try each word against known function names
        #    Skip short words to avoid false positives from English words.
        for word in query.split():
            clean = word.strip("?.,!\"'(){}[]`~@#$%^&*+=<>/\\|:;")
            if not clean or len(clean) < 3:
                continue
            matches = self._call_graph.find_node(clean)
            matches = [m for m in matches if not m.startswith("unresolved::")]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                # Prefer exact qualified_name match
                for m in matches:
                    meta = self._call_graph.get_node_meta(m)
                    if meta and meta.qualified_name.lower() == clean.lower():
                        return m
                return matches[0]

        # 2. Semantic search fallback
        if self._embedder and self._embedder.is_indexed:
            qr = self._embedder.query(query, top_k=1)
            if qr.top:
                return qr.top.node_id

        return None

    def _get_explainer(self):
        """Get the appropriate explainer instance."""
        if self._mock_llm:
            return MockExplainer()

        if self._api_key:
            try:
                kwargs = {"api_key": self._api_key}
                if self._model:
                    kwargs["model"] = self._model
                return GeminiExplainer(**kwargs)
            except Exception:
                return MockExplainer()

        # No API key and not mock — skip LLM
        return None

    def _available_names(self) -> list[str]:
        """Return available function names for error messages."""
        if not self._call_graph:
            return []
        return [
            self._call_graph.get_node_meta(n).qualified_name
            for n in self._call_graph.all_functions()
            if self._call_graph.get_node_meta(n)
        ]


# ── Utilities ─────────────────────────────────────────────────────────────────

def _collect_py_files(path: Path) -> list[Path]:
    """Collect all .py files under path (recursively if directory)."""
    if path.is_file():
        return [path] if path.suffix == ".py" else []
    return sorted(path.rglob("*.py"))
