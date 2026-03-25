"""
tests/test_cli.py

Tests for cli.py — uses Click's CliRunner so no subprocess needed.

Run with:  pytest tests/test_cli.py -v
"""

import json
import pytest
from pathlib import Path
from click.testing import CliRunner

from cli import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def sample_file(tmp_path):
    """A simple Python file with a clear call chain."""
    code = """\
def validate_token(token):
    if not token:
        raise ValueError("Missing token")
    return decode_jwt(token)

def decode_jwt(token):
    pass

def authenticate(request):
    token = extract_token(request)
    return validate_token(token)

def extract_token(request):
    return request.get("auth", "")

def get_profile(request):
    authenticate(request)

def admin_panel(request):
    authenticate(request)
"""
    f = tmp_path / "auth.py"
    f.write_text(code)
    return f


@pytest.fixture
def sample_dir(tmp_path):
    """Two Python files that cross-reference each other."""
    routes = """\
def handle_login(request):
    process_login(request)

def handle_profile(request):
    process_login(request)
"""
    service = """\
def process_login(request):
    validate(request)

def validate(request):
    pass
"""
    (tmp_path / "routes.py").write_text(routes)
    (tmp_path / "service.py").write_text(service)
    return tmp_path


# ─────────────────────────────────────────────
# 1. analyze command — basic
# ─────────────────────────────────────────────

def test_analyze_exits_zero(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--mock-llm",
    ])
    assert result.exit_code == 0, result.output


def test_analyze_shows_target_name(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--mock-llm",
    ])
    assert "validate_token" in result.output


def test_analyze_shows_risk_level(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--mock-llm",
    ])
    # One of the four risk levels must appear
    assert any(level in result.output for level in ["LOW", "MEDIUM", "HIGH", "CRITICAL"])


def test_analyze_shows_direct_callers(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--mock-llm",
    ])
    assert "authenticate" in result.output


def test_analyze_shows_transitive_callers(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--mock-llm",
    ])
    # get_profile and admin_panel call authenticate which calls validate_token
    assert "get_profile" in result.output or "admin_panel" in result.output


def test_analyze_shows_llm_explanation(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--mock-llm",
    ])
    assert "Impact Summary" in result.output or "LLM Explanation" in result.output


# ─────────────────────────────────────────────
# 2. analyze command — flags
# ─────────────────────────────────────────────

def test_analyze_no_llm_flag(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--no-llm",
    ])
    assert result.exit_code == 0
    # LLM section should NOT appear
    assert "Impact Summary" not in result.output
    assert "LLM Explanation" not in result.output


def test_analyze_depth_flag(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--mock-llm",
        "--depth", "1",
    ])
    assert result.exit_code == 0


def test_analyze_unknown_target_exits_nonzero(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "does_not_exist",
        "--no-llm",
    ])
    assert result.exit_code != 0


def test_analyze_directory_path(runner, sample_dir):
    result = runner.invoke(cli, [
        "analyze", str(sample_dir),
        "--target", "validate",
        "--mock-llm",
    ])
    assert result.exit_code == 0
    assert "validate" in result.output


# ─────────────────────────────────────────────
# 3. analyze command — JSON output
# ─────────────────────────────────────────────

def test_analyze_json_out_valid_json(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--no-llm",
        "--json-out",
    ])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, dict)


def test_analyze_json_has_target_key(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--no-llm", "--json-out",
    ])
    data = json.loads(result.output)
    assert "target" in data
    assert data["target"]["name"] == "validate_token"


def test_analyze_json_has_risk_key(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--no-llm", "--json-out",
    ])
    data = json.loads(result.output)
    assert "risk" in data
    assert data["risk"]["level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert 0 <= data["risk"]["score"] <= 100


def test_analyze_json_has_callers(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--no-llm", "--json-out",
    ])
    data = json.loads(result.output)
    assert "direct_callers" in data
    assert "transitive_callers" in data
    direct_names = [c["name"] for c in data["direct_callers"]]
    assert "authenticate" in direct_names


def test_analyze_json_has_cycle_field(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--no-llm", "--json-out",
    ])
    data = json.loads(result.output)
    assert "in_cycle" in data
    assert isinstance(data["in_cycle"], bool)


def test_analyze_json_with_mock_llm_has_explanation(runner, sample_file):
    result = runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token",
        "--mock-llm", "--json-out",
    ])
    data = json.loads(result.output)
    assert "explanation" in data
    assert data["explanation"]["summary"] is not None


# ─────────────────────────────────────────────
# 4. scan command
# ─────────────────────────────────────────────

def test_scan_exits_zero(runner, sample_file):
    result = runner.invoke(cli, ["scan", str(sample_file)])
    assert result.exit_code == 0


def test_scan_shows_all_functions(runner, sample_file):
    result = runner.invoke(cli, ["scan", str(sample_file)])
    for name in ["validate_token", "decode_jwt", "authenticate", "extract_token"]:
        assert name in result.output


def test_scan_json_out(runner, sample_file):
    result = runner.invoke(cli, ["scan", str(sample_file), "--json-out"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, list)
    names = [fn["qualified_name"] for fn in data]
    assert "validate_token" in names


def test_scan_directory(runner, sample_dir):
    result = runner.invoke(cli, ["scan", str(sample_dir)])
    assert result.exit_code == 0
    assert "process_login" in result.output
    assert "validate" in result.output


# ─────────────────────────────────────────────
# 5. graph command
# ─────────────────────────────────────────────

def test_graph_exits_zero(runner, sample_file):
    result = runner.invoke(cli, ["graph", str(sample_file)])
    assert result.exit_code == 0


def test_graph_shows_edges(runner, sample_file):
    result = runner.invoke(cli, ["graph", str(sample_file)])
    # authenticate → validate_token edge should appear
    assert "authenticate" in result.output
    assert "validate_token" in result.output


def test_graph_json_out(runner, sample_file):
    result = runner.invoke(cli, ["graph", str(sample_file), "--json-out"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, dict)
    # authenticate should have validate_token as a callee
    assert "authenticate" in data
    assert "validate_token" in data["authenticate"]


def test_graph_shows_stats(runner, sample_file):
    result = runner.invoke(cli, ["graph", str(sample_file)])
    assert "functions" in result.output
    assert "edges" in result.output


# ─────────────────────────────────────────────
# 6. version and help
# ─────────────────────────────────────────────

def test_version_flag(runner):
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "0.2.0" in result.output


def test_help_flag(runner):
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "analyze" in result.output
    assert "scan" in result.output
    assert "graph" in result.output


def test_analyze_help(runner):
    result = runner.invoke(cli, ["analyze", "--help"])
    assert "--target" in result.output
    assert "--depth" in result.output
    assert "--no-llm" in result.output


def test_help_shows_agent(runner):
    result = runner.invoke(cli, ["--help"])
    assert "agent" in result.output


# ─────────────────────────────────────────────
# 7. agent command
# ─────────────────────────────────────────────

def test_agent_exits_zero(runner, sample_file):
    result = runner.invoke(cli, [
        "agent", str(sample_file), "validate_token",
        "--mock-llm",
    ])
    assert result.exit_code == 0, result.output


def test_agent_shows_target(runner, sample_file):
    result = runner.invoke(cli, [
        "agent", str(sample_file), "validate_token",
        "--mock-llm",
    ])
    assert "validate_token" in result.output


def test_agent_shows_rag_retrieval(runner, sample_file):
    result = runner.invoke(cli, [
        "agent", str(sample_file), "validate_token",
        "--mock-llm",
    ])
    assert "RAG Retrieval" in result.output


def test_agent_json_out(runner, sample_file):
    result = runner.invoke(cli, [
        "agent", str(sample_file), "validate_token",
        "--mock-llm", "--json-out",
    ])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["action"] == "analyze"
    assert data["target"]["name"] == "validate_token"
    assert "rag" in data
    assert data["rag"]["strategy"] == "hybrid"


def test_agent_no_rag_flag(runner, sample_file):
    result = runner.invoke(cli, [
        "agent", str(sample_file), "validate_token",
        "--mock-llm", "--no-rag", "--json-out",
    ])
    data = json.loads(result.output)
    assert data["rag"]["strategy"] is None
    assert data["rag"]["retrieved_count"] == 0


def test_agent_natural_language_query(runner, sample_file):
    result = runner.invoke(cli, [
        "agent", str(sample_file),
        "What happens if I change validate_token?",
        "--mock-llm",
    ])
    assert result.exit_code == 0
    assert "validate_token" in result.output


def test_agent_help(runner):
    result = runner.invoke(cli, ["agent", "--help"])
    assert "--mock-llm" in result.output
    assert "--no-rag" in result.output
    assert "QUERY" in result.output
