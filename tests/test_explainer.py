"""
tests/test_explainer.py

Tests for graphlens/llm/explainer.py

All tests use MockExplainer — no Gemini API key required.
The GeminiExplainer integration test is marked with @pytest.mark.integration
and only runs when GEMINI_API_KEY is set in the environment.

Run unit tests:        pytest tests/test_explainer.py -v
Run integration test:  pytest tests/test_explainer.py -v -m integration
"""

import os
import pytest

from graphlens.core.parser import PythonASTParser
from graphlens.core.graph import CallGraphBuilder, CallGraph
from graphlens.core.analyzer import ImpactAnalyzer
from graphlens.llm.explainer import (
    MockExplainer,
    GeminiExplainer,
    ExplanationResult,
    _split_sections,
    _extract_bullets,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_report(source: str, target: str, filename: str = "sample.py"):
    pr = PythonASTParser().parse_source(source, file_path=filename)
    cg = CallGraph(CallGraphBuilder().add_parse_result(pr).build())
    return ImpactAnalyzer(cg).analyze(target)


# ─────────────────────────────────────────────
# 1. MockExplainer — result structure
# ─────────────────────────────────────────────

def test_mock_returns_explanation_result():
    src = "def foo(): pass"
    report = make_report(src, "foo")
    result = MockExplainer().explain(report)
    assert isinstance(result, ExplanationResult)


def test_mock_explanation_contains_target_name():
    src = "def validate_token(): pass"
    report = make_report(src, "validate_token")
    result = MockExplainer().explain(report)
    assert "validate_token" in result.explanation


def test_mock_explanation_contains_risk_level():
    src = "def solo(): pass"
    report = make_report(src, "solo")
    result = MockExplainer().explain(report)
    assert report.risk_level.value in result.explanation


def test_mock_explanation_contains_risk_score():
    src = "def solo(): pass"
    report = make_report(src, "solo")
    result = MockExplainer().explain(report)
    assert str(report.risk_score) in result.explanation


def test_mock_warnings_match_risk_reasons():
    src = """
def a(): target()
def target(): pass
"""
    report = make_report(src, "target")
    result = MockExplainer().explain(report)
    for reason in report.risk_reasons:
        assert reason in result.change_warnings


def test_mock_suggested_tests_for_direct_callers():
    src = """
def caller_one(): target()
def caller_two(): target()
def target(): pass
"""
    report = make_report(src, "target")
    result = MockExplainer().explain(report)
    test_text = " ".join(result.suggested_tests)
    assert "caller_one" in test_text or "caller_two" in test_text


def test_mock_no_suggested_tests_for_isolated():
    src = "def alone(): pass"
    report = make_report(src, "alone")
    result = MockExplainer().explain(report)
    assert result.suggested_tests == []


def test_mock_cycle_warning_in_explanation():
    src = """
def ping(): pong()
def pong(): ping()
"""
    report = make_report(src, "ping")
    result = MockExplainer().explain(report)
    assert "cycle" in result.explanation.lower()


def test_mock_model_used_is_mock():
    src = "def f(): pass"
    report = make_report(src, "f")
    result = MockExplainer().explain(report)
    assert result.model_used == "mock"


def test_mock_raw_response_is_string():
    src = "def f(): pass"
    report = make_report(src, "f")
    result = MockExplainer().explain(report)
    assert isinstance(result.raw_response, str)


# ─────────────────────────────────────────────
# 2. GeminiExplainer initialisation
# ─────────────────────────────────────────────

def test_gemini_raises_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key not provided"):
        GeminiExplainer(api_key=None)


def test_gemini_accepts_env_var(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-init-test")
    # Should not raise during construction (API call happens on .explain())
    explainer = GeminiExplainer()
    assert explainer.model_name == GeminiExplainer.DEFAULT_MODEL


def test_gemini_accepts_explicit_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    explainer = GeminiExplainer(api_key="explicit-fake-key")
    assert explainer.model_name == GeminiExplainer.DEFAULT_MODEL


def test_gemini_custom_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    explainer = GeminiExplainer(model="gemini-2.5-pro")
    assert explainer.model_name == "gemini-2.5-pro"


# ─────────────────────────────────────────────
# 3. Response parsing helpers
# ─────────────────────────────────────────────

def test_split_sections_basic():
    text = """
## Impact Summary
This is the summary.

## What To Watch Out For
- Risk one
- Risk two

## Suggested Tests
- Test one
"""
    sections = _split_sections(text)
    assert "Impact Summary" in sections
    assert "What To Watch Out For" in sections
    assert "Suggested Tests" in sections


def test_split_sections_summary_content():
    text = "## Impact Summary\nChanging this breaks everything.\n## Suggested Tests\n- test"
    sections = _split_sections(text)
    assert "breaks everything" in sections["Impact Summary"]


def test_split_sections_empty_text():
    assert _split_sections("") == {}


def test_split_sections_no_headers():
    text = "Just some plain text without headers."
    sections = _split_sections(text)
    assert sections == {}


def test_split_sections_bold_headers():
    text = "**Impact Summary**\nSome content\n**Suggested Tests**\n- a test"
    sections = _split_sections(text)
    assert "Impact Summary" in sections
    assert "Suggested Tests" in sections


def test_extract_bullets_dash():
    text = "- first item\n- second item\n- third item"
    bullets = _extract_bullets(text)
    assert bullets == ["first item", "second item", "third item"]


def test_extract_bullets_asterisk():
    text = "* first\n* second"
    bullets = _extract_bullets(text)
    assert "first" in bullets
    assert "second" in bullets


def test_extract_bullets_skips_empty_lines():
    text = "- item one\n\n- item two"
    bullets = _extract_bullets(text)
    assert len(bullets) == 2


def test_extract_bullets_empty_text():
    assert _extract_bullets("") == []


def test_extract_bullets_no_bullets():
    text = "This has no bullets at all."
    # Short sentences filtered, long ones kept as plain items
    bullets = _extract_bullets(text)
    assert isinstance(bullets, list)


# ─────────────────────────────────────────────
# 4. Integration test (requires real API key)
# ─────────────────────────────────────────────

@pytest.mark.integration
def test_gemini_real_api_call():
    """
    Calls the real Gemini API. Only runs when GEMINI_API_KEY is set.
    Run with: pytest tests/test_explainer.py -m integration
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if skip_condition := not api_key:
        pytest.skip("GEMINI_API_KEY not set — skipping integration test")

    src = """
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

def get_user_profile(request):
    authenticate(request)

def admin_dashboard(request):
    authenticate(request)
"""
    report = make_report(src, "validate_token")
    explainer = GeminiExplainer(api_key=api_key)
    result = explainer.explain(report)

    # Structural checks — not content-dependent
    assert isinstance(result.explanation, str)
    assert len(result.explanation) > 50
    assert isinstance(result.suggested_tests, list)
    assert isinstance(result.change_warnings, list)
    assert result.model_used == GeminiExplainer.DEFAULT_MODEL

    # Grounding check — LLM must mention the target
    assert "validate_token" in result.explanation or "validate_token" in result.raw_response
