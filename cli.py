"""
cli.py

GraphLens command-line interface.

Commands:
    graphlens scan      -- parse a file/dir and list all discovered functions
    graphlens graph     -- print the call graph as a text adjacency list
    graphlens analyze   -- full impact analysis on a target function
    graphlens agent     -- RAG-enhanced agentic analysis (natural language query)

Usage examples:
    python cli.py scan samples/auth.py
    python cli.py graph samples/auth.py
    python cli.py analyze samples/auth.py --target validate_token
    python cli.py analyze samples/auth.py --target validate_token --no-llm
    python cli.py agent samples/auth.py "What happens if I change validate_token?"
"""

import sys
import json
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from rich import box

from graphlens.core.parser import PythonASTParser
from graphlens.core.graph import CallGraphBuilder, CallGraph
from graphlens.core.analyzer import ImpactAnalyzer, ImpactReport, RiskLevel
from graphlens.llm.explainer import GeminiExplainer, MockExplainer
from graphlens.llm.agent import GraphLensAgent

from graphlens.config import (
    GraphLensConfig, config_exists, load_config, save_config, 
    reset_config, get_index_dir, save_index_meta, load_index_meta
)

console = Console()


# ── Risk level colours ────────────────────────────────────────────────────────

RISK_STYLE = {
    RiskLevel.LOW:      ("bright_green",  "✦ LOW"),
    RiskLevel.MEDIUM:   ("yellow",        "▲ MEDIUM"),
    RiskLevel.HIGH:     ("orange1",       "● HIGH"),
    RiskLevel.CRITICAL: ("bold red",      "■ CRITICAL"),
}


# ── CLI group ─────────────────────────────────────────────────────────────────

@click.group()
@click.version_option("0.1.0", prog_name="graphlens")
def cli():
    """
    GraphLens — deterministic code review and change impact analysis.

    Combines static call-graph analysis with RAG-enhanced LLM explanation
    to give you a grounded, hallucination-resistant impact report.
    """


# ── scan command ──────────────────────────────────────────────────────────────

@cli.command()
@click.argument("path", type=click.Path(exists=True), default=".")
@click.option("--json-out", is_flag=True, default=False, help="Output as JSON.")
def scan(path, json_out):
    """
    Parse PATH and list all discovered functions.

    Useful for finding the exact function name to pass to --target.

    \b
    Examples:
        python cli.py scan samples/auth.py
        python cli.py scan src/
    """
    py_files = _collect_py_files(path)
    parser = PythonASTParser()
    all_functions = []

    for f in py_files:
        result = parser.parse_file(f)
        for fn in result.functions:
            all_functions.append({
                "file": str(f),
                "qualified_name": fn.qualified_name,
                "lineno": fn.lineno,
                "class": fn.class_name,
                "calls_count": len(fn.calls),
            })

    if json_out:
        click.echo(json.dumps(all_functions, indent=2))
        return

    console.print(
        Rule("[bold]GraphLens[/bold] · Function Scanner", style="dim"))

    table = Table(box=box.SIMPLE_HEAD, show_header=True,
                  header_style="bold dim")
    table.add_column("Function", style="cyan", no_wrap=True)
    table.add_column("Class", style="dim")
    table.add_column("File", style="dim")
    table.add_column("Line", justify="right", style="dim")
    table.add_column("Calls", justify="right")

    for fn in sorted(all_functions, key=lambda x: x["file"]):
        table.add_row(
            fn["qualified_name"],
            fn["class"] or "—",
            Path(fn["file"]).name,
            str(fn["lineno"]),
            str(fn["calls_count"]),
        )

    console.print(table)
    console.print(
        f"\n  [dim]Total: {len(all_functions)} function(s) across {len(py_files)} file(s)[/dim]")


# ── graph command ─────────────────────────────────────────────────────────────

@cli.command("graph")
@click.argument("path", type=click.Path(exists=True))
@click.option("--json-out", is_flag=True, default=False, help="Output adjacency list as JSON.")
def show_graph(path, json_out):
    """
    Print the call graph as a text adjacency list.

    Shows every edge: caller → callee.

    \b
    Examples:
        python cli.py graph samples/auth.py
        python cli.py graph src/ --json-out
    """
    py_files = _collect_py_files(path)
    parser = PythonASTParser()
    builder = CallGraphBuilder()

    for f in py_files:
        result = parser.parse_file(f)
        if not result.errors:
            builder.add_parse_result(result)

    build_result = builder.build()
    cg = CallGraph(build_result)

    if json_out:
        adjacency = {}
        for node in cg.all_functions():
            meta = cg.get_node_meta(node)
            callees = [
                cg.get_node_meta(c).qualified_name
                for c in cg.direct_callees(node)
                if cg.get_node_meta(c)
            ]
            adjacency[meta.qualified_name] = callees
        click.echo(json.dumps(adjacency, indent=2))
        return

    stats = cg.stats()
    console.print(Rule("[bold]GraphLens[/bold] · Call Graph", style="dim"))
    console.print(
        f"  [dim]{stats['known_functions']} functions  "
        f"· {stats['total_edges']} edges  "
        f"· cycles: {'yes' if stats['has_cycles'] else 'no'}[/dim]\n"
    )

    for node in sorted(cg.all_functions()):
        meta = cg.get_node_meta(node)
        if not meta:
            continue
        callees = [
            cg.get_node_meta(c).qualified_name
            for c in cg.direct_callees(node)
            if cg.get_node_meta(c)
        ]
        if callees:
            console.print(f"  [cyan]{meta.qualified_name}[/cyan]")
            for callee in callees:
                console.print(f"    [dim]→[/dim] {callee}")
        else:
            console.print(
                f"  [dim]{meta.qualified_name}[/dim]  [dim](no outgoing calls)[/dim]")


# ── analyze command ───────────────────────────────────────────────────────────

@cli.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--target", "-t", required=True, help="Function name to analyse (partial match ok).")
@click.option("--depth", "-d", default=5, show_default=True, help="Max transitive depth.")
@click.option("--no-llm", is_flag=True, default=False, help="Skip LLM explanation (graph only).")
@click.option("--mock-llm", is_flag=True, default=False, help="Use mock LLM (no API key needed).")
@click.option("--json-out", is_flag=True, default=False, help="Print JSON instead of rich output.")
@click.option("--api-key", envvar="GEMINI_API_KEY", default=None, help="Gemini API key.")
def analyze(path, target, depth, no_llm, mock_llm, json_out, api_key):
    """
    Analyse the impact of changing a target function.

    PATH can be a single .py file or a directory (all .py files are scanned).

    \b
    Examples:
        python cli.py analyze samples/auth.py --target validate_token
        python cli.py analyze src/ --target validate_token --depth 3
        python cli.py analyze samples/auth.py --target validate_token --no-llm
    """
    if not config_exists():
        console.print("[yellow]No config found. Please run `graphlens init` first.[/yellow]")
        sys.exit(1)

    # ── 1. Parse ──────────────────────────────────────────────────────
    py_files = _collect_py_files(path)
    if not py_files:
        console.print("[red]No Python files found at the given path.[/red]")
        sys.exit(1)

    if not json_out:
        console.print(
            Rule("[bold]GraphLens[/bold] · Static Impact Analysis", style="dim"))
        console.print(f"  [dim]Scanning {len(py_files)} file(s)...[/dim]")

    parser = PythonASTParser()
    builder = CallGraphBuilder()
    parse_errors = []

    for f in py_files:
        result = parser.parse_file(f)
        if result.errors:
            parse_errors.extend(result.errors)
        else:
            builder.add_parse_result(result)

    if parse_errors and not json_out:
        for err in parse_errors:
            console.print(f"  [yellow]⚠ Parse warning: {err}[/yellow]")

    # ── 2. Build graph ────────────────────────────────────────────────
    build_result = builder.build()
    cg = CallGraph(build_result)

    # ── 3. Analyze ────────────────────────────────────────────────────
    analyzer = ImpactAnalyzer(cg, max_depth=depth)
    try:
        report = analyzer.analyze(target)
    except ValueError as e:
        console.print(f"\n[red]Error:[/red] {e}")
        sys.exit(1)

    # ── 4. LLM explanation ────────────────────────────────────────────
    explanation_result = None
    if not no_llm:
        if mock_llm:
            explainer = MockExplainer()
        else:
            if not api_key:
                console.print(
                    "\n[yellow]No GEMINI_API_KEY found — falling back to --mock-llm.[/yellow]\n"
                    "[dim]Set the env var or pass --api-key to use the real API.[/dim]\n"
                )
                explainer = MockExplainer()
            else:
                try:
                    explainer = GeminiExplainer(api_key=api_key)
                except Exception as e:
                    console.print(
                        f"[yellow]LLM init failed ({e}) — using mock.[/yellow]")
                    explainer = MockExplainer()

        if not json_out:
            console.print("  [dim]Generating explanation...[/dim]\n")

        try:
            explanation_result = explainer.explain(report)
        except Exception as e:
            if not json_out:
                console.print(f"[yellow]LLM call failed: {e}[/yellow]")

    # ── 5. Output ─────────────────────────────────────────────────────
    if json_out:
        _print_json(report, explanation_result)
    else:
        _print_rich(report, explanation_result)


# ── agent command ─────────────────────────────────────────────────────────────

@cli.command()
@click.argument("path", type=click.Path(exists=True))
@click.argument("query")
@click.option("--depth", "-d", default=5, show_default=True, help="Max transitive depth.")
@click.option("--no-rag", is_flag=True, default=False, help="Disable RAG retrieval.")
@click.option("--mock-llm", is_flag=True, default=False, help="Use mock LLM (no API key needed).")
@click.option("--json-out", is_flag=True, default=False, help="Print JSON instead of rich output.")
@click.option("--api-key", envvar="GEMINI_API_KEY", default=None, help="Gemini API key.")
def agent(path, query, depth, no_rag, mock_llm, json_out, api_key):
    """
    RAG-enhanced agentic analysis using natural language.

    Accepts a free-text QUERY and automatically resolves the target function,
    retrieves relevant context via vector search, and generates a grounded
    explanation.

    \b
    Examples:
        python cli.py agent samples/auth.py "What happens if I change validate_token?"
        python cli.py agent src/ "impact of modifying the database connection" --mock-llm
        python cli.py agent samples/auth.py "callers of authenticate" --no-rag
    """
    use_llm_mock = mock_llm or not api_key

    if not json_out:
        console.print(
            Rule("[bold]GraphLens[/bold] · Agentic Analysis", style="dim"))
        console.print(f"  [dim]Query: \"{query}\"[/dim]\n")

    # ── Initialize agent ──────────────────────────────────────────────
    try:
        a = GraphLensAgent(
            path=path,
            api_key=api_key,
            use_rag=not no_rag,
            mock_llm=use_llm_mock,
            max_depth=depth,
        )
        stats = a.initialize()
    except (FileNotFoundError, ValueError) as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    if not json_out:
        console.print(
            f"  [dim]Indexed {stats['known_functions']} functions "
            f"across {stats['files_parsed']} file(s)"
            + (f"  ·  RAG: {stats['rag_indexed']} embedded" if not no_rag else "")
            + "[/dim]\n"
        )

    # ── Run analysis ──────────────────────────────────────────────────
    response = a.analyze(query, depth=depth)

    if not response.ok:
        console.print(f"[red]Error:[/red] {response.error}")
        sys.exit(1)

    # ── Output ────────────────────────────────────────────────────────
    if json_out:
        _print_agent_json(response)
    else:
        _print_agent_rich(response)


# ── Rich output: analyze ──────────────────────────────────────────────────────

def _print_rich(report: ImpactReport, explanation_result):
    risk_color, risk_label = RISK_STYLE[report.risk_level]

    # Header panel
    header = Text()
    header.append(f"  {report.target_name}\n", style="bold white")
    header.append(f"  {report.target_file}  ", style="dim")
    header.append(f"line {report.target_lineno}\n\n", style="dim")
    header.append("  Risk  ", style="dim")
    header.append(f"{risk_label}  ", style=f"bold {risk_color}")
    header.append(f"(score {report.risk_score}/100)\n", style="dim")
    header.append("  Total affected  ", style="dim")
    header.append(f"{report.total_affected} function(s)", style="bold white")

    console.print(
        Panel(header, title="[bold]Target Function[/bold]", border_style="dim"))

    if report.in_cycle:
        cycle_str = "  ·  ".join(report.cycle_members)
        console.print(Panel(
            f"[bold red]⚠ Recursive cycle detected[/bold red]\n[dim]{cycle_str}[/dim]",
            border_style="red",
        ))

    # Callers / callees tables
    if report.direct_callers:
        console.print(
            f"\n[bold]Direct callers[/bold] [dim]({len(report.direct_callers)})[/dim]")
        t = Table(box=box.SIMPLE_HEAD, show_header=True,
                  header_style="bold dim", padding=(0, 1))
        t.add_column("Function", style="cyan")
        t.add_column("File", style="dim")
        t.add_column("Line", justify="right", style="dim")
        for fn in report.direct_callers:
            t.add_row(fn.qualified_name, Path(
                fn.file_path).name, str(fn.lineno))
        console.print(t)

    if report.transitive_callers:
        console.print(
            f"\n[bold]Transitive callers[/bold] [dim]({len(report.transitive_callers)})[/dim]")
        t = Table(box=box.SIMPLE_HEAD, show_header=True,
                  header_style="bold dim", padding=(0, 1))
        t.add_column("Function", style="cyan")
        t.add_column("Depth", justify="right")
        t.add_column("File", style="dim")
        t.add_column("Line", justify="right", style="dim")
        for fn in sorted(report.transitive_callers, key=lambda f: f.depth):
            t.add_row(fn.qualified_name, str(fn.depth),
                      Path(fn.file_path).name, str(fn.lineno))
        console.print(t)

    if report.direct_callees:
        console.print(
            f"\n[bold]Dependencies (direct callees)[/bold] [dim]({len(report.direct_callees)})[/dim]")
        t = Table(box=box.SIMPLE_HEAD, show_header=True,
                  header_style="bold dim", padding=(0, 1))
        t.add_column("Function", style="green")
        t.add_column("File", style="dim")
        t.add_column("Line", justify="right", style="dim")
        for fn in report.direct_callees:
            t.add_row(fn.qualified_name, Path(
                fn.file_path).name, str(fn.lineno))
        console.print(t)

    # Risk reasons
    console.print("\n[bold]Risk reasons[/bold]")
    for reason in report.risk_reasons:
        console.print(f"  [dim]•[/dim] {reason}")

    # LLM explanation
    if explanation_result:
        console.print()
        console.print(Rule("[dim]LLM Explanation[/dim]", style="dim"))

        console.print(Panel(
            explanation_result.explanation,
            title="[bold]Impact Summary[/bold]",
            border_style="dim",
            padding=(1, 2),
        ))

        if explanation_result.change_warnings:
            console.print("\n[bold]What To Watch Out For[/bold]")
            for w in explanation_result.change_warnings:
                console.print(f"  [yellow]▲[/yellow] {w}")

        if explanation_result.suggested_tests:
            console.print("\n[bold]Suggested Tests[/bold]")
            for t in explanation_result.suggested_tests:
                console.print(f"  [green]✓[/green] {t}")

        console.print(
            f"\n  [dim]model: {explanation_result.model_used}  "
            f"· prompt ~{explanation_result.prompt_tokens_est} tokens[/dim]"
        )

    console.print()


# ── Rich output: agent ────────────────────────────────────────────────────────

def _print_agent_rich(response):
    report = response.impact_report
    risk_color, risk_label = RISK_STYLE[report.risk_level]

    # Header
    header = Text()
    header.append(f"  {report.target_name}\n", style="bold white")
    header.append(f"  {report.target_file}  ", style="dim")
    header.append(f"line {report.target_lineno}\n\n", style="dim")
    header.append("  Risk  ", style="dim")
    header.append(f"{risk_label}  ", style=f"bold {risk_color}")
    header.append(f"(score {report.risk_score}/100)\n", style="dim")
    header.append("  Total affected  ", style="dim")
    header.append(f"{report.total_affected} function(s)", style="bold white")
    console.print(
        Panel(header, title="[bold]Target Function[/bold]", border_style="dim"))

    # RAG retrieval info
    if response.retrieval:
        ret = response.retrieval
        console.print(
            f"\n[bold]RAG Retrieval[/bold] [dim]({ret.strategy})[/dim]")
        t = Table(box=box.SIMPLE_HEAD, show_header=True,
                  header_style="bold dim", padding=(0, 1))
        t.add_column("Function", style="cyan")
        t.add_column("Role", style="dim")
        t.add_column("Reason", style="dim")
        t.add_column("Similarity", justify="right")
        for fn in ret.retrieved:
            sim = f"{fn.similarity:.2f}"
            t.add_row(fn.qualified_name, fn.role, fn.retrieval_reason, sim)
        console.print(t)

    # Callers
    if report.direct_callers:
        console.print(
            f"\n[bold]Direct callers[/bold] [dim]({len(report.direct_callers)})[/dim]")
        for fn in report.direct_callers:
            console.print(
                f"  [cyan]{fn.qualified_name}[/cyan]  [dim]{Path(fn.file_path).name}:{fn.lineno}[/dim]")

    if report.transitive_callers:
        console.print(
            f"\n[bold]Transitive callers[/bold] [dim]({len(report.transitive_callers)})[/dim]")
        for fn in sorted(report.transitive_callers, key=lambda f: f.depth):
            console.print(
                f"  [dim][depth {fn.depth}][/dim] [cyan]{fn.qualified_name}[/cyan]")

    # Risk reasons
    console.print("\n[bold]Risk reasons[/bold]")
    for reason in report.risk_reasons:
        console.print(f"  [dim]•[/dim] {reason}")

    # LLM explanation
    if response.explanation:
        console.print()
        console.print(
            Rule("[dim]LLM Explanation (RAG-enhanced)[/dim]", style="dim"))
        console.print(Panel(
            response.explanation.explanation,
            title="[bold]Impact Summary[/bold]",
            border_style="dim",
            padding=(1, 2),
        ))

        if response.explanation.change_warnings:
            console.print("\n[bold]What To Watch Out For[/bold]")
            for w in response.explanation.change_warnings:
                console.print(f"  [yellow]▲[/yellow] {w}")

        if response.explanation.suggested_tests:
            console.print("\n[bold]Suggested Tests[/bold]")
            for t in response.explanation.suggested_tests:
                console.print(f"  [green]✓[/green] {t}")

    # Steps log
    console.print()
    console.print(Rule("[dim]Agent Steps[/dim]", style="dim"))
    for step in response.steps:
        console.print(f"  [dim]›[/dim] {step}")
    console.print()


# ── JSON output: analyze ──────────────────────────────────────────────────────

def _print_json(report: ImpactReport, explanation_result):
    output = {
        "target": {
            "name": report.target_name,
            "file": report.target_file,
            "lineno": report.target_lineno,
        },
        "risk": {
            "level": report.risk_level.value,
            "score": report.risk_score,
            "reasons": report.risk_reasons,
        },
        "in_cycle": report.in_cycle,
        "cycle_members": report.cycle_members,
        "total_affected": report.total_affected,
        "direct_callers": [
            {"name": f.qualified_name, "file": f.file_path, "lineno": f.lineno}
            for f in report.direct_callers
        ],
        "transitive_callers": [
            {"name": f.qualified_name, "file": f.file_path,
                "lineno": f.lineno, "depth": f.depth}
            for f in report.transitive_callers
        ],
        "direct_callees": [
            {"name": f.qualified_name, "file": f.file_path, "lineno": f.lineno}
            for f in report.direct_callees
        ],
        "agent": {
            "explanation": explanation_result.explanation if explanation_result else None,
            "warnings": explanation_result.change_warnings if explanation_result else [],
            "suggested_tests": explanation_result.suggested_tests if explanation_result else [],
            "model": explanation_result.model_used if explanation_result else None,
        },
    }
    click.echo(json.dumps(output, indent=2))


# ── JSON output: agent ───────────────────────────────────────────────────────

def _print_agent_json(response):
    report = response.impact_report
    output = {
        "query": response.query,
        "action": response.action,
        "target": {
            "name": response.target_name,
            "node_id": response.target_node_id,
            "file": report.target_file,
            "lineno": report.target_lineno,
        },
        "risk": {
            "level": report.risk_level.value,
            "score": report.risk_score,
            "reasons": report.risk_reasons,
        },
        "total_affected": report.total_affected,
        "direct_callers": [
            {"name": f.qualified_name, "file": f.file_path, "lineno": f.lineno}
            for f in report.direct_callers
        ],
        "transitive_callers": [
            {"name": f.qualified_name, "file": f.file_path,
                "lineno": f.lineno, "depth": f.depth}
            for f in report.transitive_callers
        ],
        "rag": {
            "strategy": response.retrieval.strategy if response.retrieval else None,
            "retrieved_count": len(response.retrieval.retrieved) if response.retrieval else 0,
            "retrieved": [
                {"name": fn.qualified_name, "role": fn.role, "reason": fn.retrieval_reason,
                 "similarity": round(fn.similarity, 3)}
                for fn in (response.retrieval.retrieved if response.retrieval else [])
            ],
        },
        "explanation": {
            "summary": response.explanation.explanation if response.explanation else None,
            "warnings": response.explanation.change_warnings if response.explanation else [],
            "suggested_tests": response.explanation.suggested_tests if response.explanation else [],
            "model": response.explanation.model_used if response.explanation else None,
        },
        "steps": response.steps,
        "elapsed_seconds": round(response.elapsed_seconds, 3),
    }
    click.echo(json.dumps(output, indent=2))


# ── Helpers ───────────────────────────────────────────────────────────────────

EXCLUDE_DIRS = {".venv", "venv", "env", ".git", "node_modules", "dist", "build", "__pycache__"}

def _collect_py_files(path: str) -> list[Path]:
    """Return all .py files under path safely (ignoring venvs, etc)."""
    p = Path(path)
    if p.is_file():
        return [p] if p.suffix == ".py" else []
    
    collected = []
    for f in p.rglob("*.py"):
        # Check if any parent part is in Exclude list
        if any(part in EXCLUDE_DIRS for part in f.parts):
            continue
        collected.append(f)
    return sorted(collected)


# ── Entry point ───────────────────────────────────────────────────────────────

# ── init command ─────────────────────────────────────────────────────────────

@cli.command()
def init():
    """First-time setup wizard for GraphLens."""
    if config_exists():
        if not click.confirm("Config already exists. Do you want to overwrite it?"):
            console.print("Keeping existing config.")
            return

    key = click.prompt("Gemini API Key", hide_input=True)
    depth = click.prompt("Default analysis depth", type=int, default=5)
    top_k = click.prompt("RAG top-k results", type=int, default=8)
    model = click.prompt("Model name", default="gemini-1.5-flash")
    
    cfg = GraphLensConfig(
        gemini_api_key=key,
        analysis_depth=depth,
        rag_top_k=top_k,
        model_name=model
    )
    save_config(cfg)
    console.print("[green]✓ Configuration saved to ~/.graphlens/config.json[/green]")

# ── reset command ────────────────────────────────────────────────────────────

@cli.command()
def reset():
    """Delete the global configuration file."""
    if not config_exists():
        console.print("No config file found.")
        return
    if click.confirm("Are you sure you want to delete your config?"):
        reset_config()
        console.print("[green]✓ Config deleted.[/green]")

# ── status command ───────────────────────────────────────────────────────────

@cli.command()
@click.argument("path", type=click.Path(), default=".")
def status(path):
    """Show current config and index status for a given project path."""
    if not config_exists():
        console.print("[yellow]No config found. Run `graphlens init`.[/yellow]")
        return
        
    cfg = load_config()
    key_display = f"...{cfg.gemini_api_key[-4:]}" if cfg.gemini_api_key else "Not set"
    console.print(f"Global Config: depth={cfg.analysis_depth}, API Key={key_display}")
    
    meta = load_index_meta(path)
    if meta:
        console.print(f"Index status for {path}: {meta.get('function_count', 0)} functions, {meta.get('edge_count', 0)} edges.")
    else:
        console.print(f"No index found for {path}.")

# ── index command ────────────────────────────────────────────────────────────
@cli.command()
def index():
    """Parse and embed the current directory into ChromaDB."""
    pass

if __name__ == "__main__":
    cli()
