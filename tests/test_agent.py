"""
tests/test_agent.py

Tests for graphlens/llm/agent.py — the agentic orchestrator.

All tests use MockExplainer (no API key needed) and in-memory ChromaDB.

Run:    pytest tests/test_agent.py -v
"""

import os
import tempfile
import pytest

from graphlens.core.analyzer import ImpactReport, RiskLevel
from graphlens.llm.explainer import ExplanationResult
from graphlens.llm.agent import GraphLensAgent, AgentResponse


# ── Fixture: write sample Python files to a temp dir ──────────────────────────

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


@pytest.fixture
def sample_dir(tmp_path):
    """Create a temp dir with a sample auth.py file."""
    f = tmp_path / "auth.py"
    f.write_text(AUTH_SOURCE)
    return tmp_path


@pytest.fixture
def agent(sample_dir):
    """Return a fully initialized agent with mock LLM."""
    a = GraphLensAgent(str(sample_dir), mock_llm=True, use_rag=True)
    a.initialize()
    return a


# ─────────────────────────────────────────────
# 1. Construction
# ─────────────────────────────────────────────

def test_agent_creates(sample_dir):
    a = GraphLensAgent(str(sample_dir))
    assert not a.is_initialized


def test_agent_with_options(sample_dir):
    a = GraphLensAgent(
        str(sample_dir), mock_llm=True, use_rag=False, max_depth=3
    )
    assert not a.is_initialized


# ─────────────────────────────────────────────
# 2. Initialization
# ─────────────────────────────────────────────

def test_initialize_returns_stats(sample_dir):
    a = GraphLensAgent(str(sample_dir), mock_llm=True)
    stats = a.initialize()
    assert stats["files_parsed"] == 1
    assert stats["known_functions"] == 6
    assert stats["total_edges"] > 0
    assert stats["rag_indexed"] == 6


def test_is_initialized_after_init(agent):
    assert agent.is_initialized


def test_initialize_no_rag(sample_dir):
    a = GraphLensAgent(str(sample_dir), use_rag=False)
    stats = a.initialize()
    assert stats["rag_indexed"] == 0


def test_initialize_missing_path():
    a = GraphLensAgent("/nonexistent/path/xyz")
    with pytest.raises(FileNotFoundError):
        a.initialize()


def test_initialize_no_python_files(tmp_path):
    (tmp_path / "readme.md").write_text("# hello")
    a = GraphLensAgent(str(tmp_path))
    with pytest.raises(ValueError, match="No Python files"):
        a.initialize()


def test_initialize_single_file(tmp_path):
    f = tmp_path / "single.py"
    f.write_text("def hello(): pass")
    a = GraphLensAgent(str(f), mock_llm=True)
    stats = a.initialize()
    assert stats["known_functions"] == 1


# ─────────────────────────────────────────────
# 3. Target resolution
# ─────────────────────────────────────────────

def test_resolve_exact_name(agent):
    r = agent.analyze("validate_token")
    assert r.ok
    assert r.target_name == "validate_token"


def test_resolve_name_in_sentence(agent):
    r = agent.analyze("What happens if I change validate_token?")
    assert r.ok
    assert r.target_name == "validate_token"


def test_resolve_via_semantic_fallback(agent):
    # No exact word match, but semantic search should find something
    r = agent.analyze("authentication token checking")
    assert r.ok
    assert r.target_name is not None


def test_resolve_failure_no_rag(sample_dir):
    # Without RAG, a truly unknown name should fail
    a = GraphLensAgent(str(sample_dir), mock_llm=True, use_rag=False)
    a.initialize()
    r = a.analyze("xyzzy_nonexistent_func_12345")
    assert not r.ok
    assert "Could not resolve" in r.error


# ─────────────────────────────────────────────
# 4. Full analysis pipeline
# ─────────────────────────────────────────────

def test_analyze_returns_agent_response(agent):
    r = agent.analyze("validate_token")
    assert isinstance(r, AgentResponse)
    assert r.action == "analyze"


def test_analyze_has_impact_report(agent):
    r = agent.analyze("validate_token")
    assert r.impact_report is not None
    assert isinstance(r.impact_report, ImpactReport)
    assert r.impact_report.target_name == "validate_token"


def test_analyze_has_explanation(agent):
    r = agent.analyze("validate_token")
    assert r.explanation is not None
    assert isinstance(r.explanation, ExplanationResult)
    assert "validate_token" in r.explanation.explanation


def test_analyze_has_rag_retrieval(agent):
    r = agent.analyze("validate_token")
    assert r.retrieval is not None
    assert len(r.retrieval.retrieved) > 0
    assert r.retrieval.strategy == "hybrid"


def test_analyze_has_rag_context(agent):
    r = agent.analyze("validate_token")
    assert r.rag_context is not None
    assert "RETRIEVAL-AUGMENTED CONTEXT" in r.rag_context


def test_analyze_has_steps(agent):
    r = agent.analyze("validate_token")
    assert len(r.steps) >= 4  # resolve, analyze, retrieve, explain, done
    assert any("Resolving" in s for s in r.steps)
    assert any("Done" in s for s in r.steps)


def test_analyze_has_elapsed(agent):
    r = agent.analyze("validate_token")
    assert r.elapsed_seconds > 0


def test_analyze_risk_level(agent):
    r = agent.analyze("validate_token")
    assert r.impact_report.risk_level in RiskLevel


def test_analyze_custom_depth(agent):
    r = agent.analyze("validate_token", depth=2)
    assert r.ok
    assert r.impact_report.analysis_depth == 2


def test_analyze_without_init(sample_dir):
    a = GraphLensAgent(str(sample_dir), mock_llm=True)
    r = a.analyze("validate_token")
    assert not r.ok
    assert "not initialized" in r.error.lower()


# ─────────────────────────────────────────────
# 5. Follow-up queries (statefulness)
# ─────────────────────────────────────────────

def test_multiple_queries_reuse_state(agent):
    r1 = agent.analyze("validate_token")
    r2 = agent.analyze("authenticate")
    assert r1.ok and r2.ok
    assert r1.target_name != r2.target_name


def test_different_targets(agent):
    names = set()
    for query in ["validate_token", "decode_jwt", "get_profile"]:
        r = agent.analyze(query)
        assert r.ok
        names.add(r.target_name)
    assert len(names) == 3


# ─────────────────────────────────────────────
# 6. Analysis without RAG
# ─────────────────────────────────────────────

def test_analyze_no_rag(sample_dir):
    a = GraphLensAgent(str(sample_dir), mock_llm=True, use_rag=False)
    a.initialize()
    r = a.analyze("validate_token")
    assert r.ok
    assert r.retrieval is None
    assert r.rag_context is None
    assert r.explanation is not None  # mock LLM still works


def test_analyze_no_llm(sample_dir):
    a = GraphLensAgent(str(sample_dir), mock_llm=False, use_rag=True)
    a.initialize()
    r = a.analyze("validate_token")
    assert r.ok
    assert r.explanation is None  # no API key, no mock → no explanation
    assert r.impact_report is not None  # analysis still works


# ─────────────────────────────────────────────
# 7. Scan command
# ─────────────────────────────────────────────

def test_scan_returns_functions(agent):
    functions = agent.scan()
    assert len(functions) == 6
    names = [f["qualified_name"] for f in functions]
    assert "validate_token" in names
    assert "authenticate" in names


def test_scan_has_expected_fields(agent):
    functions = agent.scan()
    for fn in functions:
        assert "qualified_name" in fn
        assert "file" in fn
        assert "lineno" in fn
        assert "calls_count" in fn


def test_scan_before_init(sample_dir):
    a = GraphLensAgent(str(sample_dir))
    assert a.scan() == []


# ─────────────────────────────────────────────
# 8. Graph command
# ─────────────────────────────────────────────

def test_get_graph_returns_adjacency(agent):
    g = agent.get_graph()
    assert isinstance(g, dict)
    assert "authenticate" in g
    assert "validate_token" in g["authenticate"]


def test_get_graph_before_init(sample_dir):
    a = GraphLensAgent(str(sample_dir))
    assert a.get_graph() == {}


# ─────────────────────────────────────────────
# 9. AgentResponse structure
# ─────────────────────────────────────────────

def test_response_ok_on_success(agent):
    r = agent.analyze("validate_token")
    assert r.ok is True
    assert r.error is None


def test_response_ok_on_failure(sample_dir):
    a = GraphLensAgent(str(sample_dir), mock_llm=True, use_rag=False)
    a.initialize()
    r = a.analyze("nonexistent_xyz_12345")
    assert r.ok is False
    assert r.error is not None


def test_response_query_stored(agent):
    r = agent.analyze("validate_token")
    assert r.query == "validate_token"


# ─────────────────────────────────────────────
# 10. Multi-file project
# ─────────────────────────────────────────────

def test_multi_file_project(tmp_path):
    (tmp_path / "auth.py").write_text(AUTH_SOURCE)
    (tmp_path / "db.py").write_text(
        "def fetch_users():\n    pass\n\ndef fetch_orders():\n    pass\n"
    )
    a = GraphLensAgent(str(tmp_path), mock_llm=True)
    stats = a.initialize()
    assert stats["files_parsed"] == 2
    assert stats["known_functions"] == 8  # 6 auth + 2 db

    r = a.analyze("validate_token")
    assert r.ok

    r2 = a.analyze("fetch_users")
    assert r2.ok
    assert r2.target_name == "fetch_users"
