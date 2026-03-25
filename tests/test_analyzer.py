"""
tests/test_analyzer.py

Tests for graphlens/core/analyzer.py

Run with:  pytest tests/test_analyzer.py -v
"""

import pytest
from graphlens.core.parser import PythonASTParser
from graphlens.core.graph import CallGraphBuilder, CallGraph
from graphlens.core.analyzer import ImpactAnalyzer, RiskLevel


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_graph(source: str, filename: str = "sample.py") -> CallGraph:
    pr = PythonASTParser().parse_source(source, file_path=filename)
    return CallGraph(CallGraphBuilder().add_parse_result(pr).build())


def make_analyzer(source: str, filename: str = "sample.py", depth: int = 5) -> ImpactAnalyzer:
    return ImpactAnalyzer(make_graph(source, filename), max_depth=depth)


# ─────────────────────────────────────────────
# 1. Basic report structure
# ─────────────────────────────────────────────

def test_report_target_name_correct():
    src = """
def validate(): pass
"""
    report = make_analyzer(src).analyze("validate")
    assert report.target_name == "validate"


def test_report_target_lineno():
    src = "\n\ndef target(): pass\n"
    report = make_analyzer(src).analyze("target")
    assert report.target_lineno == 3


def test_report_has_all_fields():
    src = "def solo(): pass"
    report = make_analyzer(src).analyze("solo")
    assert report.risk_level is not None
    assert isinstance(report.risk_score, int)
    assert isinstance(report.risk_reasons, list)
    assert isinstance(report.direct_callers, list)
    assert isinstance(report.transitive_callers, list)
    assert isinstance(report.in_cycle, bool)


# ─────────────────────────────────────────────
# 2. Direct callers / callees
# ─────────────────────────────────────────────

def test_direct_callers_captured():
    src = """
def a(): target()
def b(): target()
def target(): pass
"""
    report = make_analyzer(src).analyze("target")
    names = [f.qualified_name for f in report.direct_callers]
    assert "a" in names
    assert "b" in names


def test_direct_callees_captured():
    src = """
def target():
    helper_one()
    helper_two()

def helper_one(): pass
def helper_two(): pass
"""
    report = make_analyzer(src).analyze("target")
    names = [f.qualified_name for f in report.direct_callees]
    assert "helper_one" in names
    assert "helper_two" in names


def test_isolated_function_has_no_direct_callers():
    src = "def alone(): pass"
    report = make_analyzer(src).analyze("alone")
    assert report.direct_callers == []


def test_direct_caller_depth_is_one():
    src = """
def caller(): target()
def target(): pass
"""
    report = make_analyzer(src).analyze("target")
    assert all(f.depth == 1 for f in report.direct_callers)


# ─────────────────────────────────────────────
# 3. Transitive callers
# ─────────────────────────────────────────────

def test_transitive_callers_captured():
    src = """
def top():    middle()
def middle(): target()
def target(): pass
"""
    report = make_analyzer(src).analyze("target")
    trans_names = [f.qualified_name for f in report.transitive_callers]
    assert "top" in trans_names


def test_transitive_callers_have_depth_gt_one():
    src = """
def top():    middle()
def middle(): target()
def target(): pass
"""
    report = make_analyzer(src).analyze("target")
    assert all(f.depth > 1 for f in report.transitive_callers)


def test_transitive_not_duplicated_in_direct():
    src = """
def top():    middle()
def middle(): target()
def target(): pass
"""
    report = make_analyzer(src).analyze("target")
    direct_names = {f.qualified_name for f in report.direct_callers}
    trans_names = {f.qualified_name for f in report.transitive_callers}
    assert direct_names.isdisjoint(trans_names)


def test_depth_limit_respected():
    src = """
def a(): b()
def b(): c()
def c(): d()
def d(): target()
def target(): pass
"""
    # depth=2 → only c and d should appear as callers
    report = make_analyzer(src, depth=2).analyze("target")
    all_names = {f.qualified_name for f in report.all_callers()}
    assert "d" in all_names      # depth 1
    assert "c" in all_names      # depth 2
    assert "b" not in all_names  # depth 3 — cut off
    assert "a" not in all_names  # depth 4 — cut off


# ─────────────────────────────────────────────
# 4. total_affected
# ─────────────────────────────────────────────

def test_total_affected_equals_direct_plus_transitive():
    src = """
def a(): target()
def b(): a()
def target(): pass
"""
    report = make_analyzer(src).analyze("target")
    assert report.total_affected == len(
        report.direct_callers) + len(report.transitive_callers)


def test_total_affected_zero_for_isolated():
    src = "def alone(): pass"
    report = make_analyzer(src).analyze("alone")
    assert report.total_affected == 0


# ─────────────────────────────────────────────
# 5. Risk scoring
# ─────────────────────────────────────────────

def test_isolated_function_is_low_risk():
    src = "def leaf(): pass"
    report = make_analyzer(src).analyze("leaf")
    assert report.risk_level == RiskLevel.LOW


def test_many_direct_callers_raises_risk():
    src = """
def a(): target()
def b(): target()
def c(): target()
def d(): target()
def e(): target()
def f(): target()
def g(): target()
def h(): target()
def target(): pass
"""
    report = make_analyzer(src).analyze("target")
    assert report.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)


def test_risk_score_is_between_0_and_100():
    src = """
def a(): b()
def b(): c()
def c(): target()
def target(): pass
"""
    report = make_analyzer(src).analyze("target")
    assert 0 <= report.risk_score <= 100


def test_risk_score_higher_with_more_callers():
    few_src = """
def a(): target()
def target(): pass
"""
    many_src = """
def a(): target()
def b(): target()
def c(): target()
def d(): e()
def e(): target()
def target(): pass
"""
    few_report = make_analyzer(few_src).analyze("target")
    many_report = make_analyzer(many_src).analyze("target")
    assert many_report.risk_score > few_report.risk_score


def test_cycle_increases_risk_score():
    no_cycle_src = """
def a(): target()
def target(): pass
"""
    cycle_src = """
def a(): target()
def target(): a()
"""
    nc = make_analyzer(no_cycle_src).analyze("target")
    c = make_analyzer(cycle_src).analyze("target")
    assert c.risk_score > nc.risk_score


def test_risk_reasons_not_empty():
    src = "def f(): pass"
    report = make_analyzer(src).analyze("f")
    assert len(report.risk_reasons) >= 1


# ─────────────────────────────────────────────
# 6. Cycle detection
# ─────────────────────────────────────────────

def test_no_cycle_reported_for_linear_chain():
    src = """
def a(): b()
def b(): pass
"""
    report = make_analyzer(src).analyze("b")
    assert report.in_cycle is False
    assert report.cycle_members == []


def test_cycle_detected_and_reported():
    src = """
def ping(): pong()
def pong(): ping()
"""
    report = make_analyzer(src).analyze("ping")
    assert report.in_cycle is True
    assert "ping" in report.cycle_members
    assert "pong" in report.cycle_members


# ─────────────────────────────────────────────
# 7. Error handling
# ─────────────────────────────────────────────

def test_analyze_unknown_name_raises():
    src = "def foo(): pass"
    with pytest.raises(ValueError, match="No function matching"):
        make_analyzer(src).analyze("does_not_exist")


def test_analyze_ambiguous_name_raises():
    src = """
def process(): pass
def process_data(): pass
"""
    # "process" matches both "process" and "process_data"
    with pytest.raises(ValueError, match="Ambiguous"):
        make_analyzer(src).analyze("process")


def test_analyze_node_unknown_raises():
    src = "def foo(): pass"
    with pytest.raises(ValueError, match="not in graph"):
        make_analyzer(src).analyze_node("nonexistent.py::ghost")


# ─────────────────────────────────────────────
# 8. LLM context serialisation
# ─────────────────────────────────────────────

def test_llm_context_contains_target_name():
    src = """
def caller(): target()
def target(): pass
"""
    report = make_analyzer(src).analyze("target")
    ctx = report.to_llm_context()
    assert "target" in ctx


def test_llm_context_contains_risk_level():
    src = "def f(): pass"
    report = make_analyzer(src).analyze("f")
    ctx = report.to_llm_context()
    assert report.risk_level.value in ctx


def test_llm_context_contains_caller_names():
    src = """
def alpha(): target()
def target(): pass
"""
    report = make_analyzer(src).analyze("target")
    ctx = report.to_llm_context()
    assert "alpha" in ctx


def test_llm_context_has_start_and_end_markers():
    src = "def f(): pass"
    report = make_analyzer(src).analyze("f")
    ctx = report.to_llm_context()
    assert "GRAPHLENS STATIC ANALYSIS REPORT" in ctx
    assert "END OF REPORT" in ctx


def test_llm_context_cycle_warning_present():
    src = """
def a(): b()
def b(): a()
"""
    report = make_analyzer(src).analyze("a")
    ctx = report.to_llm_context()
    assert "CYCLE DETECTED" in ctx
