"""
tests/test_cli.py

Tests for the deployable CLI (cli.py)
Uses Click's CliRunner — no subprocess needed.

Run with:  pytest tests/test_cli.py -v
"""

import json
import pytest
from pathlib import Path
from unittest.mock import patch
from click.testing import CliRunner

from cli import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def sample_file(tmp_path):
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
    (tmp_path / "routes.py").write_text(
        "def handle_login(req): process(req)\n"
        "def handle_profile(req): process(req)\n"
    )
    (tmp_path / "service.py").write_text(
        "def process(req): validate(req)\n"
        "def validate(req): pass\n"
    )
    return tmp_path


@pytest.fixture
def configured_runner(tmp_path, runner):
    """Runner with a patched config so tests don't touch ~/.graphlens"""
    from graphlens.config import GraphLensConfig
    cfg = GraphLensConfig(
        gemini_api_key="fake-key",
        analysis_depth=5,
        rag_top_k=8,
    )
    with patch("cli.load_config", return_value=cfg), \
         patch("cli.config_exists", return_value=True), \
         patch("cli.save_index_meta"), \
         patch("cli.load_index_meta", return_value=None), \
         patch("cli.get_index_dir", return_value=str(tmp_path / "db")):
        yield runner


# ─────────────────────────────────────────────
# 1. init command
# ─────────────────────────────────────────────

def test_init_shows_wizard_prompt(runner, tmp_path):
    with patch("cli.config_exists", return_value=False), \
         patch("cli.save_config"), \
         patch("graphlens.config.CONFIG_DIR", tmp_path):
        result = runner.invoke(cli, ["init"], input="fake-api-key\n5\n8\ngemini-1.5-flash\n")
    assert result.exit_code == 0 or "key" in result.output.lower()


def test_init_existing_config_asks_to_rerun(runner, tmp_path):
    from graphlens.config import GraphLensConfig
    cfg = GraphLensConfig(gemini_api_key="existingkey1234")
    with patch("cli.config_exists", return_value=True), \
         patch("cli.load_config", return_value=cfg), \
         patch("cli.save_config"):
        result = runner.invoke(cli, ["init"], input="n\n")
    assert result.exit_code == 0
    assert "Keeping existing" in result.output or "existing" in result.output.lower()


# ─────────────────────────────────────────────
# 2. scan command
# ─────────────────────────────────────────────

def test_scan_exits_zero(runner, sample_file):
    result = runner.invoke(cli, ["scan", str(sample_file)])
    assert result.exit_code == 0


def test_scan_shows_functions(runner, sample_file):
    result = runner.invoke(cli, ["scan", str(sample_file)])
    for name in ["validate_token", "decode_jwt", "authenticate"]:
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
    assert "process" in result.output
    assert "validate" in result.output


def test_scan_default_path(runner, sample_file):
    """scan with no path arg defaults to cwd"""
    with runner.isolated_filesystem():
        sample_file.parent.joinpath("auth.py")
        import shutil
        shutil.copy(str(sample_file), "auth.py")
        result = runner.invoke(cli, ["scan"])
        assert result.exit_code == 0


# ─────────────────────────────────────────────
# 3. graph command
# ─────────────────────────────────────────────

def test_graph_exits_zero(runner, sample_file):
    result = runner.invoke(cli, ["graph", str(sample_file)])
    assert result.exit_code == 0


def test_graph_shows_edges(runner, sample_file):
    result = runner.invoke(cli, ["graph", str(sample_file)])
    assert "authenticate" in result.output
    assert "validate_token" in result.output


def test_graph_json_out(runner, sample_file):
    result = runner.invoke(cli, ["graph", str(sample_file), "--json-out"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert "authenticate" in data
    assert "validate_token" in data["authenticate"]


def test_graph_shows_stats(runner, sample_file):
    result = runner.invoke(cli, ["graph", str(sample_file)])
    assert "functions" in result.output
    assert "edges" in result.output


# ─────────────────────────────────────────────
# 4. analyze command
# ─────────────────────────────────────────────

def test_analyze_requires_config(runner, sample_file):
    with patch("cli.config_exists", return_value=False):
        result = runner.invoke(cli, [
            "analyze", str(sample_file),
            "--target", "validate_token", "--mock-llm",
        ])
    assert result.exit_code != 0
    assert "init" in result.output


def test_analyze_exits_zero(configured_runner, sample_file):
    result = configured_runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token", "--mock-llm",
    ])
    assert result.exit_code == 0, result.output


def test_analyze_shows_target_name(configured_runner, sample_file):
    result = configured_runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token", "--mock-llm",
    ])
    assert "validate_token" in result.output


def test_analyze_shows_risk_level(configured_runner, sample_file):
    result = configured_runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token", "--mock-llm",
    ])
    assert any(lv in result.output for lv in ["LOW", "MEDIUM", "HIGH", "CRITICAL"])


def test_analyze_shows_direct_callers(configured_runner, sample_file):
    result = configured_runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token", "--mock-llm",
    ])
    assert "authenticate" in result.output


def test_analyze_no_llm_skips_explanation(configured_runner, sample_file):
    result = configured_runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token", "--no-llm",
    ])
    assert result.exit_code == 0
    assert "Impact Summary" not in result.output
    assert "Agentic" not in result.output


def test_analyze_unknown_target_fails(configured_runner, sample_file):
    result = configured_runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "ghost_function", "--no-llm",
    ])
    assert result.exit_code != 0


def test_analyze_json_out(configured_runner, sample_file):
    result = configured_runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token", "--no-llm", "--json-out",
    ])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["target"]["name"] == "validate_token"
    assert data["risk"]["level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert "direct_callers" in data
    assert "transitive_callers" in data


def test_analyze_json_with_mock_llm(configured_runner, sample_file):
    result = configured_runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token", "--mock-llm", "--json-out",
    ])
    data = json.loads(result.output)
    assert data["agent"]["explanation"] is not None
    assert data["agent"]["model"] == "mock"


def test_analyze_directory(configured_runner, sample_dir):
    result = configured_runner.invoke(cli, [
        "analyze", str(sample_dir),
        "--target", "validate", "--mock-llm",
    ])
    assert result.exit_code == 0


def test_analyze_depth_override(configured_runner, sample_file):
    result = configured_runner.invoke(cli, [
        "analyze", str(sample_file),
        "--target", "validate_token", "--no-llm", "--depth", "2",
    ])
    assert result.exit_code == 0


# ─────────────────────────────────────────────
# 5. status command
# ─────────────────────────────────────────────

def test_status_no_config(runner, tmp_path):
    with patch("cli.config_exists", return_value=False):
        result = runner.invoke(cli, ["status", str(tmp_path)])
    assert "init" in result.output


def test_status_with_config(runner, tmp_path):
    from graphlens.config import GraphLensConfig
    cfg = GraphLensConfig(gemini_api_key="testkey1234", analysis_depth=5, rag_top_k=8)
    with patch("cli.config_exists", return_value=True), \
         patch("cli.load_config", return_value=cfg), \
         patch("cli.load_index_meta", return_value=None):
        result = runner.invoke(cli, ["status", str(tmp_path)])
    assert result.exit_code == 0
    assert "1234" in result.output    # last 4 chars of key
    assert "5" in result.output       # depth


def test_status_with_index(runner, tmp_path):
    from graphlens.config import GraphLensConfig
    cfg  = GraphLensConfig(gemini_api_key="testkey1234")
    meta = {
        "function_count": 42,
        "edge_count": 88,
        "file_count": 5,
        "indexed_at": "2025-01-01T00:00:00",
    }
    with patch("cli.config_exists", return_value=True), \
         patch("cli.load_config", return_value=cfg), \
         patch("cli.load_index_meta", return_value=meta):
        result = runner.invoke(cli, ["status", str(tmp_path)])
    assert "42" in result.output
    assert "88" in result.output


# ─────────────────────────────────────────────
# 6. reset command
# ─────────────────────────────────────────────

def test_reset_no_config(runner):
    with patch("cli.config_exists", return_value=False):
        result = runner.invoke(cli, ["reset"])
    assert result.exit_code == 0
    assert "No config" in result.output


def test_reset_confirms_before_deleting(runner):
    with patch("cli.config_exists", return_value=True), \
         patch("cli.reset_config") as mock_reset:
        result = runner.invoke(cli, ["reset"], input="n\n")
    mock_reset.assert_not_called()


def test_reset_deletes_on_confirm(runner):
    with patch("cli.config_exists", return_value=True), \
         patch("cli.reset_config") as mock_reset:
        result = runner.invoke(cli, ["reset"], input="y\n")
    mock_reset.assert_called_once()


# ─────────────────────────────────────────────
# 7. version + help
# ─────────────────────────────────────────────

def test_version(runner):
    result = runner.invoke(cli, ["--version"])
    assert "0.1.0" in result.output


def test_help(runner):
    result = runner.invoke(cli, ["--help"])
    assert "init" in result.output
    assert "index" in result.output
    assert "analyze" in result.output
    assert "scan" in result.output
    assert "status" in result.output
