"""
tests/test_retriever.py

Tests for graphlens/llm/retriever.py

All tests use ephemeral (in-memory) ChromaDB — no API calls needed.

Run:    pytest tests/test_retriever.py -v
"""

import pytest

from graphlens.core.parser import PythonASTParser
from graphlens.core.graph import CallGraphBuilder, CallGraph
from graphlens.core.analyzer import ImpactAnalyzer, ImpactReport
from graphlens.llm.embedder import GraphEmbedder
from graphlens.llm.retriever import (
    SemanticRetriever,
    HybridRetriever,
    RetrievalResult,
    RetrievedFunction,
    build_rag_query,
    _determine_role,
    _ensure_target_included,
    _embedder_to_retrieved,
)


# ── Shared source / helpers ──────────────────────────────────────────────────

AUTH_SOURCE = """\
def authenticate(request):
    token = extract_token(request)
    return validate_token(token)

def extract_token(request):
    return request.headers.get("Authorization", "").split(" ")[-1]

def validate_token(token):
    if not token:
        raise ValueError("Missing token")
    return decode_jwt(token)

def decode_jwt(token):
    pass

def get_profile(request):
    authenticate(request)

def admin_panel(request):
    authenticate(request)
"""


def make_call_graph(source: str = AUTH_SOURCE, filename: str = "auth.py") -> CallGraph:
    pr = PythonASTParser().parse_source(source, file_path=filename)
    return CallGraph(CallGraphBuilder().add_parse_result(pr).build())


def make_indexed(source: str = AUTH_SOURCE, filename: str = "auth.py"):
    """Return (embedder, call_graph) with the graph already indexed."""
    cg = make_call_graph(source, filename)
    emb = GraphEmbedder()
    emb.index(cg)
    return emb, cg


# ─────────────────────────────────────────────
# 1. SemanticRetriever
# ─────────────────────────────────────────────

def test_semantic_returns_retrieval_result():
    emb, _ = make_indexed()
    r = SemanticRetriever(emb).retrieve("authentication", top_k=3)
    assert isinstance(r, RetrievalResult)


def test_semantic_respects_top_k():
    emb, _ = make_indexed()
    r = SemanticRetriever(emb).retrieve("authentication", top_k=2)
    assert len(r.retrieved) <= 2


def test_semantic_strategy_label():
    emb, _ = make_indexed()
    r = SemanticRetriever(emb).retrieve("token", top_k=3)
    assert r.strategy == "semantic"


def test_semantic_total_in_store():
    emb, _ = make_indexed()
    r = SemanticRetriever(emb).retrieve("anything", top_k=3)
    assert r.total_in_store == 6


def test_semantic_target_always_included():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    r = SemanticRetriever(emb).retrieve(
        "completely unrelated xyz", top_k=3, target_node_id=target_id
    )
    ids = [fn.node_id for fn in r.retrieved]
    assert target_id in ids


def test_semantic_empty_index():
    emb = GraphEmbedder()  # no index
    r = SemanticRetriever(emb).retrieve("anything", top_k=5)
    assert r.retrieved == []
    assert r.total_in_store == 0


def test_semantic_fields_present():
    emb, _ = make_indexed()
    r = SemanticRetriever(emb).retrieve("token", top_k=3)
    for fn in r.retrieved:
        assert isinstance(fn.qualified_name, str) and fn.qualified_name
        assert isinstance(fn.file_path, str)
        assert isinstance(fn.lineno, int)
        assert isinstance(fn.similarity, float)
        assert fn.retrieval_reason in ("semantic", "target")


def test_semantic_similarity_bounded():
    emb, _ = make_indexed()
    r = SemanticRetriever(emb).retrieve("auth", top_k=5)
    for fn in r.retrieved:
        assert 0.0 < fn.similarity <= 1.0


# ─────────────────────────────────────────────
# 2. HybridRetriever
# ─────────────────────────────────────────────

def test_hybrid_returns_retrieval_result():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    r = HybridRetriever(emb, cg).retrieve("token impact", target_id)
    assert isinstance(r, RetrievalResult)


def test_hybrid_strategy_label():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    r = HybridRetriever(emb, cg).retrieve("validate", target_id)
    assert r.strategy == "hybrid"


def test_hybrid_always_includes_target():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    r = HybridRetriever(emb, cg).retrieve("unrelated xyz", target_id, top_k=5)
    ids = [fn.node_id for fn in r.retrieved]
    assert target_id in ids


def test_hybrid_includes_direct_callers():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    direct_callers = [
        c for c in cg.direct_callers(target_id)
        if not c.startswith("unresolved::")
    ]
    r = HybridRetriever(emb, cg).retrieve("validate token", target_id, top_k=8)
    ids = [fn.node_id for fn in r.retrieved]
    for caller_id in direct_callers:
        assert caller_id in ids


def test_hybrid_includes_direct_callees():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    direct_callees = [
        c for c in cg.direct_callees(target_id)
        if not c.startswith("unresolved::")
    ]
    r = HybridRetriever(emb, cg).retrieve("validate token", target_id, top_k=8)
    ids = [fn.node_id for fn in r.retrieved]
    for callee_id in direct_callees:
        assert callee_id in ids


def test_hybrid_respects_top_k():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    r = HybridRetriever(emb, cg).retrieve("anything", target_id, top_k=3)
    assert len(r.retrieved) <= 3


def test_hybrid_no_duplicates():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    r = HybridRetriever(emb, cg).retrieve("validate token", target_id, top_k=8)
    ids = [fn.node_id for fn in r.retrieved]
    assert len(ids) == len(set(ids))


def test_hybrid_target_has_reason_target():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    r = HybridRetriever(emb, cg).retrieve("validate", target_id, top_k=8)
    target_fn = next((f for f in r.retrieved if f.node_id == target_id), None)
    assert target_fn is not None
    assert target_fn.retrieval_reason == "target"


def test_hybrid_neighbours_have_reason_graph():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    neighbour_ids = set(
        cg.direct_callers(target_id) + cg.direct_callees(target_id)
    )
    r = HybridRetriever(emb, cg).retrieve("validate", target_id, top_k=8)
    for fn in r.retrieved:
        if fn.node_id in neighbour_ids:
            assert fn.retrieval_reason == "graph-neighbour"


def test_hybrid_empty_index():
    emb = GraphEmbedder()
    cg = make_call_graph()
    r = HybridRetriever(emb, cg).retrieve("anything", "fake::id")
    assert r.retrieved == []
    assert r.strategy == "hybrid"


# ─────────────────────────────────────────────
# 3. RetrievalResult.to_llm_context
# ─────────────────────────────────────────────

def test_llm_context_contains_impact_report():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    report = ImpactAnalyzer(cg).analyze("validate_token")
    r = HybridRetriever(emb, cg).retrieve("validate", target_id)
    ctx = r.to_llm_context(report)
    assert "validate_token" in ctx
    assert "GRAPHLENS" in ctx


def test_llm_context_contains_retrieved_section():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    report = ImpactAnalyzer(cg).analyze("validate_token")
    r = HybridRetriever(emb, cg).retrieve("validate", target_id)
    ctx = r.to_llm_context(report)
    assert "RETRIEVED RELEVANT FUNCTIONS" in ctx


def test_llm_context_has_markers():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    report = ImpactAnalyzer(cg).analyze("validate_token")
    r = HybridRetriever(emb, cg).retrieve("validate", target_id)
    ctx = r.to_llm_context(report)
    assert "RETRIEVAL-AUGMENTED CONTEXT" in ctx
    assert "END OF CONTEXT" in ctx


def test_llm_context_contains_strategy():
    emb, cg = make_indexed()
    target_id = cg.find_node("validate_token")[0]
    report = ImpactAnalyzer(cg).analyze("validate_token")
    r = HybridRetriever(emb, cg).retrieve("validate", target_id)
    ctx = r.to_llm_context(report)
    assert "hybrid" in ctx


# ─────────────────────────────────────────────
# 4. build_rag_query
# ─────────────────────────────────────────────

def test_build_rag_query_contains_target_name():
    cg = make_call_graph()
    report = ImpactAnalyzer(cg).analyze("validate_token")
    query = build_rag_query(report)
    assert "validate_token" in query


def test_build_rag_query_is_nonempty_string():
    cg = make_call_graph()
    report = ImpactAnalyzer(cg).analyze("validate_token")
    query = build_rag_query(report)
    assert isinstance(query, str) and len(query) > 0


def test_build_rag_query_high_risk():
    src = "\n".join(
        [f"def caller_{i}(): validate_token()" for i in range(10)]
    ) + "\ndef validate_token(): pass"
    cg = make_call_graph(src, "big.py")
    report = ImpactAnalyzer(cg).analyze("validate_token")
    query = build_rag_query(report)
    assert "propagation" in query or "validate_token" in query


# ─────────────────────────────────────────────
# 5. _determine_role
# ─────────────────────────────────────────────

def test_role_entry_point():
    cg = make_call_graph()
    # get_profile has no callers but calls authenticate
    node_id = cg.find_node("get_profile")[0]
    assert _determine_role(node_id, cg) == "entry-point"


def test_role_leaf():
    cg = make_call_graph()
    # decode_jwt is called but calls nothing
    node_id = cg.find_node("decode_jwt")[0]
    assert _determine_role(node_id, cg) == "leaf"


def test_role_internal():
    cg = make_call_graph()
    # validate_token is called by authenticate, and calls decode_jwt
    node_id = cg.find_node("validate_token")[0]
    assert _determine_role(node_id, cg) == "internal"


def test_role_unknown_without_graph():
    assert _determine_role("any::id", None) == "unknown"


def test_role_unknown_missing_node():
    cg = make_call_graph()
    assert _determine_role("nonexistent::id", cg) == "unknown"


def test_role_isolated():
    src = "def lonely(): pass"
    cg = make_call_graph(src, "lone.py")
    node_id = cg.all_functions()[0]
    assert _determine_role(node_id, cg) == "isolated"


# ─────────────────────────────────────────────
# 6. _embedder_to_retrieved
# ─────────────────────────────────────────────

def test_embedder_to_retrieved_converts():
    emb, cg = make_indexed()
    er = emb.get_by_id(cg.find_node("authenticate")[0])
    rf = _embedder_to_retrieved(er, reason="semantic", call_graph=cg)
    assert isinstance(rf, RetrievedFunction)
    assert rf.qualified_name == "authenticate"
    assert rf.retrieval_reason == "semantic"
    assert rf.similarity == 1.0  # get_by_id returns distance=0 → score=1


def test_embedder_to_retrieved_role_with_graph():
    emb, cg = make_indexed()
    er = emb.get_by_id(cg.find_node("decode_jwt")[0])
    rf = _embedder_to_retrieved(er, reason="target", call_graph=cg)
    assert rf.role == "leaf"


def test_embedder_to_retrieved_role_without_graph():
    emb, _ = make_indexed()
    er = emb.query("auth", top_k=1).results[0]
    rf = _embedder_to_retrieved(er, reason="semantic", call_graph=None)
    assert rf.role == "unknown"
