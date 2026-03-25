"""
tests/test_parser.py

Tests for graphlens/core/parser.py

Run with:  pytest tests/test_parser.py -v
"""

import pytest
from graphlens.core.parser import PythonASTParser, FunctionInfo, ImportInfo


@pytest.fixture
def parser():
    return PythonASTParser()


# ─────────────────────────────────────────────
# 1. Basic function extraction
# ─────────────────────────────────────────────

def test_single_function_detected(parser):
    src = """
def greet(name):
    return f"Hello {name}"
"""
    result = parser.parse_source(src)
    assert len(result.functions) == 1
    assert result.functions[0].name == "greet"


def test_multiple_functions_detected(parser):
    src = """
def foo(): pass
def bar(): pass
def baz(): pass
"""
    result = parser.parse_source(src)
    names = [f.name for f in result.functions]
    assert names == ["foo", "bar", "baz"]


def test_function_line_numbers(parser):
    src = """def alpha():
    pass

def beta():
    pass
"""
    result = parser.parse_source(src)
    assert result.functions[0].lineno == 1
    assert result.functions[1].lineno == 4


def test_async_function_detected(parser):
    src = """
async def fetch_data(url):
    pass
"""
    result = parser.parse_source(src)
    assert len(result.functions) == 1
    assert result.functions[0].name == "fetch_data"


# ─────────────────────────────────────────────
# 2. Class method extraction
# ─────────────────────────────────────────────

def test_method_has_class_name(parser):
    src = """
class MyService:
    def process(self):
        pass
"""
    result = parser.parse_source(src)
    assert len(result.functions) == 1
    assert result.functions[0].class_name == "MyService"
    assert result.functions[0].qualified_name == "MyService.process"


def test_module_level_function_has_no_class(parser):
    src = """
def standalone():
    pass
"""
    result = parser.parse_source(src)
    assert result.functions[0].class_name is None
    assert result.functions[0].qualified_name == "standalone"


def test_multiple_methods_in_class(parser):
    src = """
class Calculator:
    def add(self, a, b): return a + b
    def subtract(self, a, b): return a - b
"""
    result = parser.parse_source(src)
    assert len(result.functions) == 2
    assert all(f.class_name == "Calculator" for f in result.functions)


# ─────────────────────────────────────────────
# 3. Call extraction
# ─────────────────────────────────────────────

def test_simple_call_detected(parser):
    src = """
def caller():
    helper()
"""
    result = parser.parse_source(src)
    assert "helper" in result.functions[0].calls


def test_method_call_detected(parser):
    src = """
def process(self):
    self.validate()
    self.save()
"""
    result = parser.parse_source(src)
    calls = result.functions[0].calls
    assert "self.validate" in calls
    assert "self.save" in calls


def test_chained_call_detected(parser):
    src = """
def run():
    result = db.session.query(User).all()
"""
    result = parser.parse_source(src)
    calls = result.functions[0].calls
    # should capture the outermost chain
    assert any("db" in c for c in calls)


def test_calls_not_leaked_across_functions(parser):
    src = """
def func_a():
    helper_a()

def func_b():
    helper_b()
"""
    result = parser.parse_source(src)
    func_a = next(f for f in result.functions if f.name == "func_a")
    func_b = next(f for f in result.functions if f.name == "func_b")
    assert "helper_a" in func_a.calls
    assert "helper_b" not in func_a.calls
    assert "helper_b" in func_b.calls


def test_no_calls_in_empty_function(parser):
    src = """
def empty():
    pass
"""
    result = parser.parse_source(src)
    assert result.functions[0].calls == []


# ─────────────────────────────────────────────
# 4. Import extraction
# ─────────────────────────────────────────────

def test_plain_import_detected(parser):
    src = "import os"
    result = parser.parse_source(src)
    assert len(result.imports) == 1
    assert result.imports[0].module == "os"
    assert result.imports[0].is_from_import is False


def test_from_import_detected(parser):
    src = "from pathlib import Path"
    result = parser.parse_source(src)
    assert len(result.imports) == 1
    assert result.imports[0].module == "pathlib"
    assert "Path" in result.imports[0].names
    assert result.imports[0].is_from_import is True


def test_multiple_names_from_import(parser):
    src = "from os.path import join, exists, dirname"
    result = parser.parse_source(src)
    assert result.imports[0].names == ["join", "exists", "dirname"]


# ─────────────────────────────────────────────
# 5. Error handling
# ─────────────────────────────────────────────

def test_syntax_error_returns_error_not_exception(parser):
    src = "def broken(:"
    result = parser.parse_source(src)
    assert len(result.errors) == 1
    assert "Syntax error" in result.errors[0]
    assert result.functions == []


def test_valid_file_has_no_errors(parser):
    src = "def clean(): pass"
    result = parser.parse_source(src)
    assert result.errors == []


def test_missing_file_returns_error(parser, tmp_path):
    result = parser.parse_file(tmp_path / "nonexistent.py")
    assert len(result.errors) == 1
    assert "Could not read file" in result.errors[0]


def test_real_file_parsing(parser, tmp_path):
    """End-to-end: write a file, parse it, verify."""
    code = """
import os
from pathlib import Path

class FileProcessor:
    def read(self, path):
        return Path(path).read_text()

    def write(self, path, content):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Path(path).write_text(content)

def run():
    fp = FileProcessor()
    fp.read("/tmp/in.txt")
    fp.write("/tmp/out.txt", "done")
"""
    f = tmp_path / "sample.py"
    f.write_text(code)

    result = parser.parse_file(f)

    assert result.errors == []
    names = [fn.qualified_name for fn in result.functions]
    assert "FileProcessor.read" in names
    assert "FileProcessor.write" in names
    assert "run" in names

    run_fn = next(fn for fn in result.functions if fn.name == "run")
    assert "FileProcessor" in run_fn.calls
    assert "fp.read" in run_fn.calls
    assert "fp.write" in run_fn.calls