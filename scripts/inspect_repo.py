"""
inspect_repo.py

GraphLens generic repository inspector and automated showcase launcher.
It generates the static call-graph mapping of any codebase and automatically
identifies structural pillars (most-called functions) and triggers a 
standalone analysis.

Usage:
  python scripts/inspect_repo.py /path/to/any/repo
"""

import sys
import time
from pathlib import Path

# Fix python path for local imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from cli import _collect_py_files
from graphlens.core.graph import CallGraphBuilder, CallGraph
from graphlens.core.parser import PythonASTParser
from graphlens.core.analyzer import ImpactAnalyzer
from graphlens.llm.explainer import MockExplainer

def inspect(repo_path: str):
    print(f"\\n[INSPECTOR] Scanning codebase at: {repo_path}")
    start_time = time.time()
    
    # ── 1. Gather code files safely ──────────────────────────────────
    py_files = _collect_py_files(repo_path)
    if not py_files:
        print("[red]No Python files found after applying standard environment exclusions.[/red]")
        sys.exit(1)
        
    print(f"[INSPECTOR] Parsing {len(py_files)} valid python source files...")
    
    parser = PythonASTParser()
    builder = CallGraphBuilder()
    
    parse_errors = 0
    for f in py_files:
        result = parser.parse_file(f)
        if result.errors:
            parse_errors += len(result.errors)
        else:
            builder.add_parse_result(result)
            
    if parse_errors:
        print(f"  ⚠ Handled {parse_errors} syntax/parsing warning(s).")
        
    cg = CallGraph(builder.build())
    stats = cg.stats()
    
    print("\\n[RESULTS] Codebase Network Topology")
    print("-" * 50)
    print(f"Total Unique Functions Indexed : {stats['known_functions']}")
    print(f"Total Connections (Edges)      : {stats['total_edges']}")
    print(f"Recursive Cycles Detected      : {'Yes' if stats['has_cycles'] else 'No'}")
    print(f"Time to construct graph        : {time.time() - start_time:.2f}s")
    print("-" * 50)
    
    if stats['known_functions'] == 0:
        print("Graph mapping is empty. Missing parsable functions.")
        return

    # ── 2. Structural Complexity Evaluation ─────────────────────────
    # We find the top 3 functions that have the most direct callers pointing to them
    print("\\n[INSPECTOR] Identifying Structural Pillars (Most Dependent/Called Functions)...")
    
    node_caller_counts = []
    for node in cg.all_functions():
        meta = cg.get_node_meta(node)
        if meta and hasattr(meta, 'qualified_name'):
            callers_count = len(cg.direct_callers(node))
            node_caller_counts.append((meta.qualified_name, callers_count))
            
    # Sort descending by caller count
    node_caller_counts.sort(key=lambda x: x[1], reverse=True)
    top_functions = node_caller_counts[:3]
    
    for i, (fn_name, calls) in enumerate(top_functions, 1):
        print(f"  #{i}  {fn_name} (called by {calls} other functions)")
        
    print()
    # ── 3. Auto-Trigger Demo ────────────────────────────────────────
    target_name = top_functions[0][0]
    print(f"[DEMO START] Automatically running Impact Analysis on top component: '{target_name}'")
    
    analyzer = ImpactAnalyzer(cg, max_depth=5)
    try:
        report = analyzer.analyze(target_name)
    except Exception as e:
        print(f"Failed to analyze target: {e}")
        return
        
    print(f"Target: {report.target_name} at {Path(report.target_file).name}:{report.target_lineno}")
    print(f"Risk Score: {report.risk_level.value} ({report.risk_score}/100)")
    print(f"Total Transitive Dependencies that will break: {report.total_affected}")
    
    if report.total_affected > 0:
        print("  » Includes calls from: ", end="")
        sample_callers = [f.qualified_name for f in report.direct_callers][:3]
        print(", ".join(sample_callers) + ("..." if len(report.direct_callers) > 3 else ""))
        
    print("\\n[MOCK-LLM] Synthesizing remediation plan...")
    # Trigger Explainer for visual demo
    explainer = MockExplainer()
    explanation = explainer.explain(report)
    
    print("-" * 50)
    print(explanation.explanation)
    print("\\nSuggestions:")
    for warn in explanation.change_warnings:
        print(f"  ! {warn}")
    print("\\nRecommended Tests:")
    for test in explanation.suggested_tests:
        print(f"  + {test}")
    print("-" * 50)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_repo.py /path/to/repo")
        sys.exit(1)
        
    repo_path = sys.argv[1]
    inspect(repo_path)
