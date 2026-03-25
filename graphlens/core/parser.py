"""
graphlens/core/parser.py

Parses a Python source file using the built-in `ast` module and extracts:
  - Function definitions (name, line number, parent class if any)
  - Function calls made inside each function
  - Import statements (module-level and inside functions)

No external dependencies — only stdlib.
"""

import ast
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FunctionInfo:
    """Everything we know about a single function definition."""
    name: str
    qualified_name: str        # e.g. "MyClass.my_method" or "my_func"
    lineno: int
    end_lineno: int
    file_path: str
    class_name: str | None     # None if it's a module-level function
    # names of functions called inside this one
    calls: list[str] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)


@dataclass
class ImportInfo:
    """Represents a single import statement."""
    module: str                # e.g. "os.path", "collections"
    # e.g. ["join", "exists"] for `from os.path import join, exists`
    names: list[str]
    lineno: int
    is_from_import: bool       # True for `from x import y`, False for `import x`


@dataclass
class ParseResult:
    """Full result of parsing one Python file."""
    file_path: str
    functions: list[FunctionInfo]
    imports: list[ImportInfo]
    errors: list[str] = field(default_factory=list)


class PythonASTParser:
    """
    Walks the AST of a Python file and collects structural information.

    Usage:
        parser = PythonASTParser()
        result = parser.parse_file("path/to/file.py")
    """

    def parse_file(self, file_path: str | Path) -> ParseResult:
        """
        Parse a single Python file and return a ParseResult.
        Returns a ParseResult with errors populated if the file can't be parsed.
        """
        path = Path(file_path)
        errors = []

        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            return ParseResult(
                file_path=str(path),
                functions=[],
                imports=[],
                errors=[f"Could not read file: {e}"]
            )

        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as e:
            return ParseResult(
                file_path=str(path),
                functions=[],
                imports=[],
                errors=[f"Syntax error at line {e.lineno}: {e.msg}"]
            )

        visitor = _ASTVisitor(str(path))
        visitor.visit(tree)

        return ParseResult(
            file_path=str(path),
            functions=visitor.functions,
            imports=visitor.imports,
            errors=errors
        )

    def parse_source(self, source: str, file_path: str = "<string>") -> ParseResult:
        """
        Parse Python source code given as a string.
        Useful for testing without writing files to disk.
        """
        try:
            tree = ast.parse(source, filename=file_path)
        except SyntaxError as e:
            return ParseResult(
                file_path=file_path,
                functions=[],
                imports=[],
                errors=[f"Syntax error at line {e.lineno}: {e.msg}"]
            )

        visitor = _ASTVisitor(file_path)
        visitor.visit(tree)

        return ParseResult(
            file_path=file_path,
            functions=visitor.functions,
            imports=visitor.imports,
        )


class _ASTVisitor(ast.NodeVisitor):
    """
    Internal AST walker. Not meant to be used directly — use PythonASTParser.

    Tracks a class_stack so we can build qualified names like "MyClass.my_method".
    Tracks a function_stack so we can assign calls to the correct parent function.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path
        self.functions: list[FunctionInfo] = []
        self.imports: list[ImportInfo] = []

        self._class_stack: list[str] = []       # current class nesting
        # current function nesting
        self._function_stack: list[FunctionInfo] = []

    # ── Class tracking ──────────────────────────────────────────────

    def visit_ClassDef(self, node: ast.ClassDef):
        self._class_stack.append(node.name)
        self.generic_visit(node)
        self._class_stack.pop()

    # ── Function / method definitions ───────────────────────────────

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self._handle_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self._handle_function(node)

    def _handle_function(self, node):
        class_name = self._class_stack[-1] if self._class_stack else None
        qualified_name = f"{class_name}.{node.name}" if class_name else node.name

        decorators = []
        for dec in node.decorator_list:
            if isinstance(dec, ast.Name):
                decorators.append(dec.id)
            elif isinstance(dec, ast.Attribute):
                decorators.append(f"{_attr_chain(dec)}")

        func_info = FunctionInfo(
            name=node.name,
            qualified_name=qualified_name,
            lineno=node.lineno,
            end_lineno=getattr(node, "end_lineno", node.lineno),
            file_path=self.file_path,
            class_name=class_name,
            decorators=decorators,
        )

        self.functions.append(func_info)
        self._function_stack.append(func_info)
        self.generic_visit(node)
        self._function_stack.pop()

    # ── Call expressions ─────────────────────────────────────────────

    def visit_Call(self, node: ast.Call):
        """Record every function call inside the current function scope."""
        if self._function_stack:
            call_name = _extract_call_name(node.func)
            if call_name:
                self._function_stack[-1].calls.append(call_name)
        self.generic_visit(node)

    # ── Imports ──────────────────────────────────────────────────────

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            self.imports.append(ImportInfo(
                module=alias.name,
                names=[alias.asname or alias.name],
                lineno=node.lineno,
                is_from_import=False,
            ))

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module:
            names = [alias.name for alias in node.names]
            self.imports.append(ImportInfo(
                module=node.module,
                names=names,
                lineno=node.lineno,
                is_from_import=True,
            ))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_call_name(node) -> str | None:
    """
    Extracts a readable name from a Call node's func attribute.
    Handles: bare names (foo), attribute access (obj.method), chained (a.b.c).
    Returns None if the call is too dynamic to name (e.g. a lambda call).
    """
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _attr_chain(node)
    return None


def _attr_chain(node) -> str:
    """Recursively builds 'a.b.c' from nested ast.Attribute nodes."""
    if isinstance(node, ast.Attribute):
        parent = _attr_chain(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""
