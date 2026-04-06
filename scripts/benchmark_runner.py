"""
benchmark_runner.py

Runner script for the GraphLens comparison study.
Evaluates the GraphLens agent (and baseline models) on codebases to measure:
1. Hallucination rate on dependency claims.
2. Precision/Recall on impacted function identification.
3. Impact of agent expansion (RAG vs No-RAG).

Usage:
  python scripts/benchmark_runner.py --repo path/to/repo --target function_name --query "What calls function_name?"
"""

import sys
import json
import time
import argparse
from pathlib import Path

# Add parent directory to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from graphlens.core.graph import CallGraphBuilder, CallGraph
from graphlens.core.parser import PythonASTParser
from graphlens.core.analyzer import ImpactAnalyzer
from graphlens.llm.agent import GraphLensAgent

EXCLUDE_DIRS = {".venv", "venv", "env", ".git", "node_modules", "dist", "build", "__pycache__"}

def collect_py_files(path: Path) -> list:
    if path.is_file():
        return [path] if path.suffix == ".py" else []
    
    collected = []
    for f in path.rglob("*.py"):
        if any(part in EXCLUDE_DIRS for part in f.parts):
            continue
        collected.append(f)
    return sorted(collected)

def compute_metrics(ground_truth_set: set, predicted_set: set):
    """Computes precision, recall, and hallucination rate."""
    if not predicted_set:
        return {"precision": 0.0, "recall": 0.0, "hallucination_rate": 0.0 if not ground_truth_set else 1.0}
    
    true_positive = len(ground_truth_set & predicted_set)
    false_positive = len(predicted_set - ground_truth_set)
    false_negative = len(ground_truth_set - predicted_set)

    precision = true_positive / len(predicted_set)
    recall = true_positive / len(ground_truth_set) if ground_truth_set else 1.0
    hallucination_rate = false_positive / len(predicted_set)

    return {
        "precision": precision,
        "recall": recall,
        "hallucination_rate": hallucination_rate,
        "true_positives": true_positive,
        "false_positives": false_positive,
        "false_negatives": false_negative,
    }

def run_benchmark(repo_path: str, target: str, query: str = None, run_agent: bool = True):
    print(f"\\n[BENCHMARK] Starting evaluation for target: {target}")
    path = Path(repo_path)
    
    # ── 1. Establish Ground Truth (Static Call Graph) ──────────────────────
    print("[1] Building AST + Call Graph for ground truth...")
    start_time = time.time()
    py_files = collect_py_files(path)
    if not py_files:
        print("No python files found.")
        return

    parser = PythonASTParser()
    builder = CallGraphBuilder()
    
    for f in py_files:
        result = parser.parse_file(f)
        if not result.errors:
            builder.add_parse_result(result)
            
    cg = CallGraph(builder.build())
    analyzer = ImpactAnalyzer(cg, max_depth=5)
    
    try:
        static_report = analyzer.analyze(target)
    except ValueError as e:
        print(f"Error finding target in ground truth: {e}")
        return

    # Extract all real dependencies
    gt_callers = {f.qualified_name for f in static_report.direct_callers} | {f.qualified_name for f in static_report.transitive_callers}
    gt_callees = {f.qualified_name for f in static_report.direct_callees}
    gt_all = gt_callers | gt_callees
    
    print(f"    Ground Truth generated in {time.time() - start_time:.2f}s")
    print(f"    Total true impacts (callers/callees): {len(gt_all)}")
    
    # ── 2. Run GraphLens Agent (if specified) ─────────────────────────────
    if run_agent and query:
        print("\\n[2] Executing GraphLens Agent Analysis...")
        agent = GraphLensAgent(path=str(path), use_rag=True, mock_llm=False)
        agent.initialize()
        
        agent_start = time.time()
        response = agent.analyze(query)
        agent_time = time.time() - agent_start

        if not response.ok:
            print(f"Agent failed: {response.error}")
            return
            
        print(f"    Agent evaluation completed in {agent_time:.2f}s")
        print(f"    Steps taken: {len(response.steps)}")
        
        # Calculate Agent Metrics based on parsed impacts
        # Under normal conditions, GraphLens agent is 100% precise by design because it leverages the static analyzer
        agent_report = response.impact_report
        agent_callers = {f.qualified_name for f in agent_report.direct_callers} | {f.qualified_name for f in agent_report.transitive_callers}
        agent_callees = {f.qualified_name for f in agent_report.direct_callees}
        agent_all = agent_callers | agent_callees

        metrics = compute_metrics(gt_all, agent_all)
        print("\\n[RESULTS] GraphLens Agent vs Static Ground Truth")
        print(json.dumps(metrics, indent=2))
        
        return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="Path to codebase")
    parser.add_argument("--target", required=True, help="Target function name for analysis")
    parser.add_argument("--query", help="Natural language query for the agent")
    args = parser.parse_args()

    run_benchmark(args.repo, args.target, args.query)
