"""
tests/test_graph.py

Tests for graphlens/core/graph.py

Run with:  pytest tests/test_graph.py -v
"""

import pytest
from graphlens.core.parser import PythonASTParser
from graphlens.core.graph import CallGraphBuilder, CallGraph


@pytest.fixture
def parser():
    return PythonASTParser()


def build_graph_from_source(source: str, filename: str = "sample.py") -> CallGraph:
    """Helper: parse source string → build CallGraph."""
    parser = PythonASTParser()
    pr = parser.parse_source(source, file_path=filename)
    result = CallGraphBuilder().add_parse_result(pr).build()
    return CallGraph(result)


# ─────────────────────────────────────────────
# 1. Node creation
# ─────────────────────────────────────────────

def test_nodes_created_for_all_functions():
    src = """
def alpha(): pass
def beta(): pass
def gamma(): pass
"""
    cg = build_graph_from_source(src)
    names = [cg.get_node_meta(n).qualified_name for n in cg.all_functions()]
    assert "alpha" in names
    assert "beta" in names
    assert "gamma" in names


def test_node_count_matches_function_count():
    src = """
def a(): pass
def b(): pass
"""
    cg = build_graph_from_source(src)
    assert len(cg.all_functions()) == 2


def test_node_metadata_stored_correctly():
    src = """
class Auth:
    def validate(self):
        pass
"""
    cg = build_graph_from_source(src)
    nodes = cg.find_node("validate")
    assert len(nodes) == 1
    meta = cg.get_node_meta(nodes[0])
    assert meta.class_name == "Auth"
    assert meta.qualified_name == "Auth.validate"
    assert meta.lineno == 3


# ─────────────────────────────────────────────
# 2. Direct caller / callee edges
# ─────────────────────────────────────────────

def test_direct_callee_edge_created():
    src = """
def caller():
    callee()

def callee():
    pass
"""
    cg = build_graph_from_source(src)
    caller_nodes = cg.find_node("caller")
    callee_nodes = cg.find_node("callee")
    assert caller_nodes and callee_nodes

    callees = cg.direct_callees(caller_nodes[0])
    callee_ids = [cg.get_node_meta(
        n).qualified_name for n in callees if cg.get_node_meta(n)]
    assert "callee" in callee_ids


def test_direct_caller_edge_reversed():
    src = """
def caller():
    target()

def target():
    pass
"""
    cg = build_graph_from_source(src)
    target_nodes = cg.find_node("target")
    callers = cg.direct_callers(target_nodes[0])
    caller_names = [cg.get_node_meta(
        n).qualified_name for n in callers if cg.get_node_meta(n)]
    assert "caller" in caller_names


def test_no_self_loops_for_non_recursive():
    src = """
def alpha():
    beta()

def beta():
    pass
"""
    cg = build_graph_from_source(src)
    alpha_nodes = cg.find_node("alpha")
    callees = cg.direct_callees(alpha_nodes[0])
    assert alpha_nodes[0] not in callees


def test_multiple_callers_for_one_target():
    src = """
def a(): shared()
def b(): shared()
def c(): shared()
def shared(): pass
"""
    cg = build_graph_from_source(src)
    shared_nodes = cg.find_node("shared")
    callers = cg.direct_callers(shared_nodes[0])
    caller_names = [cg.get_node_meta(
        n).qualified_name for n in callers if cg.get_node_meta(n)]
    assert "a" in caller_names
    assert "b" in caller_names
    assert "c" in caller_names


# ─────────────────────────────────────────────
# 3. Transitive reachability
# ─────────────────────────────────────────────

def test_transitive_callers_two_hops():
    src = """
def top():
    middle()

def middle():
    bottom()

def bottom():
    pass
"""
    cg = build_graph_from_source(src)
    bottom_nodes = cg.find_node("bottom")
    callers = cg.transitive_callers(bottom_nodes[0], max_depth=5)
    caller_names = [
        cg.get_node_meta(n).qualified_name
        for n in callers
        if cg.get_node_meta(n)
    ]
    assert "middle" in caller_names   # depth 1
    assert "top" in caller_names      # depth 2


def test_transitive_callers_depth_respected():
    src = """
def a(): b()
def b(): c()
def c(): d()
def d(): pass
"""
    cg = build_graph_from_source(src)
    d_nodes = cg.find_node("d")
    # max_depth=1 → only direct callers
    callers_d1 = cg.transitive_callers(d_nodes[0], max_depth=1)
    names_d1 = [cg.get_node_meta(
        n).qualified_name for n in callers_d1 if cg.get_node_meta(n)]
    assert "c" in names_d1
    assert "b" not in names_d1
    assert "a" not in names_d1


def test_transitive_callees():
    src = """
def entry():
    step_one()

def step_one():
    step_two()

def step_two():
    pass
"""
    cg = build_graph_from_source(src)
    entry_nodes = cg.find_node("entry")
    callees = cg.transitive_callees(entry_nodes[0], max_depth=5)
    callee_names = [cg.get_node_meta(
        n).qualified_name for n in callees if cg.get_node_meta(n)]
    assert "step_one" in callee_names
    assert "step_two" in callee_names


def test_isolated_function_has_no_callers():
    src = """
def alone():
    pass
"""
    cg = build_graph_from_source(src)
    nodes = cg.find_node("alone")
    assert cg.direct_callers(nodes[0]) == []
    assert cg.transitive_callers(nodes[0]) == {}


# ─────────────────────────────────────────────
# 4. Cycle detection
# ─────────────────────────────────────────────

def test_no_cycle_in_linear_graph():
    src = """
def a(): b()
def b(): c()
def c(): pass
"""
    cg = build_graph_from_source(src)
    assert cg.has_cycles() is False


def test_direct_cycle_detected():
    src = """
def ping(): pong()
def pong(): ping()
"""
    cg = build_graph_from_source(src)
    assert cg.has_cycles() is True


def test_cycles_list_not_empty_when_cycle_exists():
    src = """
def x(): y()
def y(): x()
"""
    cg = build_graph_from_source(src)
    cycles = cg.cycles()
    assert len(cycles) >= 1


# ─────────────────────────────────────────────
# 5. Stats and find_node
# ─────────────────────────────────────────────

def test_stats_returns_expected_keys():
    src = "def f(): pass"
    cg = build_graph_from_source(src)
    stats = cg.stats()
    assert "total_nodes" in stats
    assert "known_functions" in stats
    assert "total_edges" in stats
    assert "unresolved_calls" in stats
    assert "has_cycles" in stats


def test_find_node_case_insensitive():
    src = """
class UserService:
    def GetUser(self): pass
"""
    cg = build_graph_from_source(src)
    results = cg.find_node("getuser")
    assert len(results) == 1


def test_find_node_partial_match():
    src = """
def validate_token(): pass
def validate_user(): pass
def process(): pass
"""
    cg = build_graph_from_source(src)
    results = cg.find_node("validate")
    assert len(results) == 2


# ─────────────────────────────────────────────
# 6. Multi-file graph
# ─────────────────────────────────────────────

def test_multi_file_graph_combines_nodes():
    parser = PythonASTParser()
    src_a = "def handler(): process()"
    src_b = "def process(): pass"

    pr_a = parser.parse_source(src_a, file_path="routes.py")
    pr_b = parser.parse_source(src_b, file_path="service.py")

    result = (
        CallGraphBuilder()
        .add_parse_result(pr_a)
        .add_parse_result(pr_b)
        .build()
    )
    cg = CallGraph(result)

    names = [cg.get_node_meta(n).qualified_name for n in cg.all_functions()]
    assert "handler" in names
    assert "process" in names


def test_cross_file_edge_resolved():
    parser = PythonASTParser()
    src_a = "def handler(): process()"
    src_b = "def process(): pass"

    pr_a = parser.parse_source(src_a, file_path="routes.py")
    pr_b = parser.parse_source(src_b, file_path="service.py")

    result = (
        CallGraphBuilder()
        .add_parse_result(pr_a)
        .add_parse_result(pr_b)
        .build()
    )
    cg = CallGraph(result)

    handler_nodes = cg.find_node("handler")
    callees = cg.direct_callees(handler_nodes[0])
    callee_names = [cg.get_node_meta(
        n).qualified_name for n in callees if cg.get_node_meta(n)]
    assert "process" in callee_names
