"""
tests/test_embedder.py

Tests for graphlens/llm/embedder.py — the RAG layer.

All tests use ephemeral (in-memory) ChromaDB — nothing is written to disk.

Run:    pytest tests/test_embedder.py -v
"""

import tempfile
import pytest

from graphlens.core.parser import PythonASTParser
from graphlens.core.graph import CallGraphBuilder, CallGraph
from graphlens.llm.embedder import (
    GraphEmbedder,
    RetrievalResult,
    QueryResult,
    _build_document,
    _build_metadata,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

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

DB_SOURCE = """\
class Database:
    def connect(self):
        self.setup_pool()

    def setup_pool(self):
        pass

    def execute_query(self, sql):
        self.connect()

    def close(self):
        pass

def fetch_users():
    db = Database()
    db.execute_query("SELECT * FROM users")

def fetch_orders():
    db = Database()
    db.execute_query("SELECT * FROM orders")
"""

TINY_SOURCE = "def lone_wolf(): pass"


def make_call_graph(source: str, filename: str = "sample.py") -> CallGraph:
    """Parse source → build graph → return CallGraph."""
    pr = PythonASTParser().parse_source(source, file_path=filename)
    return CallGraph(CallGraphBuilder().add_parse_result(pr).build())


def make_embedder(source: str = AUTH_SOURCE, filename: str = "auth.py") -> GraphEmbedder:
    """Create an embedder with the given source already indexed."""
    cg = make_call_graph(source, filename)
    embedder = GraphEmbedder()
    embedder.index(cg)
    return embedder


# ─────────────────────────────────────────────
# 1. GraphEmbedder — construction
# ─────────────────────────────────────────────

def test_embedder_creates_without_args():
    embedder = GraphEmbedder()
    assert embedder.indexed_count == 0
    assert not embedder.is_indexed


def test_embedder_with_custom_collection_name():
    embedder = GraphEmbedder(collection_name="custom_test")
    assert embedder._collection_name == "custom_test"


def test_embedder_with_persist_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        embedder = GraphEmbedder(persist_directory=tmpdir)
        cg = make_call_graph(AUTH_SOURCE, "auth.py")
        embedder.index(cg)
        assert embedder.is_indexed


# ─────────────────────────────────────────────
# 2. Indexing
# ─────────────────────────────────────────────

def test_index_returns_function_count():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    embedder = GraphEmbedder()
    count = embedder.index(cg)
    # authenticate, extract_token, validate_token, decode_jwt, get_profile, admin_panel
    assert count == 6


def test_is_indexed_after_index():
    embedder = make_embedder()
    assert embedder.is_indexed


def test_indexed_count_matches():
    embedder = make_embedder()
    assert embedder.indexed_count == 6


def test_index_single_function():
    cg = make_call_graph(TINY_SOURCE, "tiny.py")
    embedder = GraphEmbedder()
    count = embedder.index(cg)
    assert count == 1


def test_index_empty_graph_raises():
    # An empty source has no functions → empty graph
    source = "# no functions here\nx = 42\n"
    cg = make_call_graph(source, "empty.py")
    embedder = GraphEmbedder()
    with pytest.raises(ValueError, match="empty call graph"):
        embedder.index(cg)


def test_index_db_source():
    cg = make_call_graph(DB_SOURCE, "db.py")
    embedder = GraphEmbedder()
    count = embedder.index(cg)
    # Database.connect, Database.setup_pool, Database.execute_query,
    # Database.close, fetch_users, fetch_orders
    assert count == 6


def test_reindex_replaces_old_data():
    embedder = GraphEmbedder()
    cg1 = make_call_graph(AUTH_SOURCE, "auth.py")
    cg2 = make_call_graph(TINY_SOURCE, "tiny.py")

    embedder.index(cg1)
    assert embedder.indexed_count == 6

    embedder.index(cg2)
    assert embedder.indexed_count == 1


def test_get_all_indexed_ids():
    embedder = make_embedder()
    ids = embedder.get_all_indexed_ids()
    assert len(ids) == 6
    assert any("authenticate" in id_ for id_ in ids)
    assert any("validate_token" in id_ for id_ in ids)


def test_get_all_indexed_ids_before_index():
    embedder = GraphEmbedder()
    assert embedder.get_all_indexed_ids() == []


# ─────────────────────────────────────────────
# 3. Querying — basic behaviour
# ─────────────────────────────────────────────

def test_query_returns_query_result():
    embedder = make_embedder()
    result = embedder.query("authentication")
    assert isinstance(result, QueryResult)


def test_query_result_has_results():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=3)
    assert len(result.results) <= 3
    assert len(result.results) > 0


def test_query_result_total_indexed():
    embedder = make_embedder()
    result = embedder.query("authentication")
    assert result.total_indexed == 6


def test_query_result_stores_query_text():
    embedder = make_embedder()
    result = embedder.query("token validation logic")
    assert result.query == "token validation logic"


def test_query_result_top_property():
    embedder = make_embedder()
    result = embedder.query("authentication")
    assert result.top is not None
    assert isinstance(result.top, RetrievalResult)


def test_query_result_top_is_none_on_empty():
    embedder = make_embedder(TINY_SOURCE, "tiny.py")
    # Query with max_distance=0 to get no results
    result = embedder.query("authentication", max_distance=0.0)
    assert result.top is None


# ─────────────────────────────────────────────
# 4. Querying — semantic relevance
# ─────────────────────────────────────────────

def test_auth_query_finds_authenticate():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=3)
    names = [r.qualified_name for r in result.results]
    assert "authenticate" in names


def test_token_query_finds_validate_token():
    embedder = make_embedder()
    result = embedder.query("token validation", top_k=3)
    names = [r.qualified_name for r in result.results]
    assert "validate_token" in names


def test_jwt_query_finds_decode_jwt():
    embedder = make_embedder()
    result = embedder.query("JWT decoding", top_k=3)
    names = [r.qualified_name for r in result.results]
    assert "decode_jwt" in names


def test_database_query_finds_db_functions():
    embedder = make_embedder(DB_SOURCE, "db.py")
    result = embedder.query("database connection", top_k=3)
    names = [r.qualified_name for r in result.results]
    assert any("connect" in n.lower() or "database" in n.lower()
               for n in names)


def test_query_finds_user_fetching():
    embedder = make_embedder(DB_SOURCE, "db.py")
    result = embedder.query("fetch user data", top_k=3)
    names = [r.qualified_name for r in result.results]
    assert "fetch_users" in names


# ─────────────────────────────────────────────
# 5. Querying — parameters
# ─────────────────────────────────────────────

def test_top_k_limits_results():
    embedder = make_embedder()
    result = embedder.query("function", top_k=2)
    assert len(result.results) <= 2


def test_top_k_greater_than_index():
    embedder = make_embedder(TINY_SOURCE, "tiny.py")
    result = embedder.query("function", top_k=100)
    assert len(result.results) == 1  # only 1 function indexed


def test_max_distance_filters():
    embedder = make_embedder()
    # Very low max_distance should filter out most/all results
    result = embedder.query(
        "something completely unrelated xyz", max_distance=0.001)
    assert len(result.results) == 0 or all(
        r.distance <= 0.001 for r in result.results)


def test_query_without_index_raises():
    embedder = GraphEmbedder()
    with pytest.raises(RuntimeError, match="No index available"):
        embedder.query("anything")


def test_query_empty_string_raises():
    embedder = make_embedder()
    with pytest.raises(ValueError, match="non-empty"):
        embedder.query("")


def test_query_whitespace_only_raises():
    embedder = make_embedder()
    with pytest.raises(ValueError, match="non-empty"):
        embedder.query("   ")


# ─────────────────────────────────────────────
# 6. RetrievalResult structure
# ─────────────────────────────────────────────

def test_retrieval_result_has_node_id():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=1)
    r = result.top
    assert r.node_id
    assert "::" in r.node_id


def test_retrieval_result_has_qualified_name():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=1)
    assert result.top.qualified_name


def test_retrieval_result_has_file_path():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=1)
    assert result.top.file_path == "auth.py"


def test_retrieval_result_has_lineno():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=1)
    assert result.top.lineno > 0


def test_retrieval_result_has_distance():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=1)
    assert isinstance(result.top.distance, float)
    assert result.top.distance >= 0


def test_retrieval_result_has_document():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=1)
    assert isinstance(result.top.document, str)
    assert len(result.top.document) > 0


def test_relevance_score_is_bounded():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=5)
    for r in result.results:
        assert 0 < r.relevance_score <= 1.0


def test_relevance_score_decreases_with_distance():
    r1 = RetrievalResult(
        node_id="a", qualified_name="a", file_path="", lineno=1,
        end_lineno=1, class_name=None, decorators=[], distance=0.1, document=""
    )
    r2 = RetrievalResult(
        node_id="b", qualified_name="b", file_path="", lineno=1,
        end_lineno=1, class_name=None, decorators=[], distance=1.0, document=""
    )
    assert r1.relevance_score > r2.relevance_score


# ─────────────────────────────────────────────
# 7. Document builder
# ─────────────────────────────────────────────

def test_build_document_contains_function_name():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    node_id = [n for n in cg.all_functions() if "authenticate" in n][0]
    meta = cg.get_node_meta(node_id)
    doc = _build_document(node_id, meta, cg)
    assert "authenticate" in doc


def test_build_document_contains_file():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    node_id = [n for n in cg.all_functions() if "authenticate" in n][0]
    meta = cg.get_node_meta(node_id)
    doc = _build_document(node_id, meta, cg)
    assert "auth.py" in doc


def test_build_document_contains_callees():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    node_id = [n for n in cg.all_functions() if "authenticate" in n][0]
    meta = cg.get_node_meta(node_id)
    doc = _build_document(node_id, meta, cg)
    assert "extract_token" in doc
    assert "validate_token" in doc


def test_build_document_contains_callers():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    node_id = [n for n in cg.all_functions() if "validate_token" in n][0]
    meta = cg.get_node_meta(node_id)
    doc = _build_document(node_id, meta, cg)
    assert "authenticate" in doc  # authenticate calls validate_token


def test_build_document_contains_class_name():
    cg = make_call_graph(DB_SOURCE, "db.py")
    node_id = [n for n in cg.all_functions() if "connect" in n][0]
    meta = cg.get_node_meta(node_id)
    doc = _build_document(node_id, meta, cg)
    assert "Database" in doc


def test_build_document_leaf_function():
    cg = make_call_graph(TINY_SOURCE, "tiny.py")
    node_id = cg.all_functions()[0]
    meta = cg.get_node_meta(node_id)
    doc = _build_document(node_id, meta, cg)
    assert "lone_wolf" in doc
    assert "Calls:" not in doc
    assert "Called by:" not in doc


# ─────────────────────────────────────────────
# 8. Metadata builder
# ─────────────────────────────────────────────

def test_build_metadata_qualified_name():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    node_id = [n for n in cg.all_functions() if "authenticate" in n][0]
    meta = cg.get_node_meta(node_id)
    md = _build_metadata(node_id, meta, cg)
    assert md["qualified_name"] == "authenticate"


def test_build_metadata_file_path():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    node_id = [n for n in cg.all_functions() if "authenticate" in n][0]
    meta = cg.get_node_meta(node_id)
    md = _build_metadata(node_id, meta, cg)
    assert md["file_path"] == "auth.py"


def test_build_metadata_lineno():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    node_id = [n for n in cg.all_functions() if "authenticate" in n][0]
    meta = cg.get_node_meta(node_id)
    md = _build_metadata(node_id, meta, cg)
    assert md["lineno"] > 0


def test_build_metadata_callee_count():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    node_id = [n for n in cg.all_functions() if "authenticate" in n][0]
    meta = cg.get_node_meta(node_id)
    md = _build_metadata(node_id, meta, cg)
    assert md["num_callees"] == 2  # extract_token + validate_token


def test_build_metadata_caller_count():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    node_id = [n for n in cg.all_functions() if "authenticate" in n][0]
    meta = cg.get_node_meta(node_id)
    md = _build_metadata(node_id, meta, cg)
    # authenticate is called by get_profile and admin_panel
    assert md["num_callers"] == 2


def test_build_metadata_class_name_for_methods():
    cg = make_call_graph(DB_SOURCE, "db.py")
    node_id = [n for n in cg.all_functions() if "connect" in n][0]
    meta = cg.get_node_meta(node_id)
    md = _build_metadata(node_id, meta, cg)
    assert md["class_name"] == "Database"


def test_build_metadata_no_class_name():
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    node_id = [n for n in cg.all_functions() if "authenticate" in n][0]
    meta = cg.get_node_meta(node_id)
    md = _build_metadata(node_id, meta, cg)
    assert md["class_name"] == ""  # empty string for ChromaDB compatibility


def test_build_metadata_all_values_are_serializable():
    """ChromaDB requires metadata values to be str, int, float, or bool."""
    cg = make_call_graph(AUTH_SOURCE, "auth.py")
    for node_id in cg.all_functions():
        meta = cg.get_node_meta(node_id)
        if meta:
            md = _build_metadata(node_id, meta, cg)
            for k, v in md.items():
                assert isinstance(v, (str, int, float, bool)), \
                    f"Metadata key '{k}' has unsupported type: {type(v)}"


# ─────────────────────────────────────────────
# 9. Context builder
# ─────────────────────────────────────────────

def test_build_context_returns_string():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=3)
    context = embedder.build_context(result)
    assert isinstance(context, str)


def test_build_context_contains_header():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=3)
    context = embedder.build_context(result)
    assert "GRAPHLENS RAG CONTEXT" in context


def test_build_context_contains_query():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=3)
    context = embedder.build_context(result)
    assert "authentication" in context


def test_build_context_contains_function_names():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=3)
    context = embedder.build_context(result)
    # Should contain at least one function name from the results
    assert any(r.qualified_name in context for r in result.results)


def test_build_context_contains_relevance_scores():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=3)
    context = embedder.build_context(result)
    assert "relevance" in context.lower()


def test_build_context_empty_results():
    embedder = make_embedder()
    empty = QueryResult(query="nothing", results=[], total_indexed=6)
    context = embedder.build_context(empty)
    assert "No relevant functions" in context


def test_build_context_contains_end_marker():
    embedder = make_embedder()
    result = embedder.query("authentication", top_k=3)
    context = embedder.build_context(result)
    assert "END RAG CONTEXT" in context


# ─────────────────────────────────────────────
# 10. Decorator handling
# ─────────────────────────────────────────────

DECORATED_SOURCE = """\
def my_decorator(func):
    return func

@my_decorator
def decorated_func():
    pass

def plain_func():
    decorated_func()
"""


def test_index_with_decorators():
    cg = make_call_graph(DECORATED_SOURCE, "deco.py")
    embedder = GraphEmbedder()
    count = embedder.index(cg)
    assert count == 3  # my_decorator, decorated_func, plain_func


def test_build_document_with_decorator():
    cg = make_call_graph(DECORATED_SOURCE, "deco.py")
    node_id = [n for n in cg.all_functions() if "decorated_func" in n][0]
    meta = cg.get_node_meta(node_id)
    doc = _build_document(node_id, meta, cg)
    assert "my_decorator" in doc


# ─────────────────────────────────────────────
# 11. Multi-file scenario
# ─────────────────────────────────────────────

def test_index_multi_file_graph():
    parser = PythonASTParser()
    builder = CallGraphBuilder()

    pr1 = parser.parse_source(AUTH_SOURCE, file_path="auth.py")
    pr2 = parser.parse_source(DB_SOURCE, file_path="db.py")

    builder.add_parse_result(pr1)
    builder.add_parse_result(pr2)

    cg = CallGraph(builder.build())
    embedder = GraphEmbedder()
    count = embedder.index(cg)

    # 6 from auth + 6 from db
    assert count == 12


def test_query_multi_file_graph():
    parser = PythonASTParser()
    builder = CallGraphBuilder()

    pr1 = parser.parse_source(AUTH_SOURCE, file_path="auth.py")
    pr2 = parser.parse_source(DB_SOURCE, file_path="db.py")

    builder.add_parse_result(pr1)
    builder.add_parse_result(pr2)

    cg = CallGraph(builder.build())
    embedder = GraphEmbedder()
    embedder.index(cg)

    # Auth query should prioritize auth functions
    auth_result = embedder.query("authentication token", top_k=3)
    auth_names = [r.qualified_name for r in auth_result.results]
    assert any("auth" in n.lower() or "token" in n.lower() for n in auth_names)

    # DB query should prioritize db functions
    db_result = embedder.query("database query execution", top_k=3)
    db_names = [r.qualified_name for r in db_result.results]
    assert any("query" in n.lower() or "execute" in n.lower() or "fetch" in n.lower()
               for n in db_names)
