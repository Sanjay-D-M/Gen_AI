# GraphLens

**GraphLens** is a precise code-review assistant that combines deterministic static analysis with the descriptive power of Large Language Models (LLMs). It analyzes the impact of changing a specific Python function across a codebase and uses the new `google-genai` SDK to generate a grounded, natural-language explanation of the change's "blast radius".

By design, GraphLens forces the LLM to ground its reasoning **solely** on the verified structural facts computed by the static graph analyzer. This drastically reduces LLM hallucinations and ensures developers only get factual impact assessments.

## Architecture

GraphLens operates in a clear 4-step pipeline:

1. **Parser (`graphlens.core.parser`)**: 
   Reads raw `.py` files and uses Python's built-in `ast` module to extract structural information without executing the code. It discovers function/method definitions, decorators, and internal call expressions.
   
2. **Graph Builder (`graphlens.core.graph`)**:
   Takes the parsed structural data and constructs a directed Call Graph using `networkx`. Nodes represent functions (identified by unique file & class qualifiers), and edges represent directed call dependencies. It resolves cross-file method invocations using a best-effort approach.

3. **Analyzer (`graphlens.core.analyzer`)**:
   Performs the core impact analysis query on the graph. Given a target function, it computes:
   - Direct callers (depth 1)
   - Transitive callers (the expanded blast radius)
   - Dependencies (callees)
   - Infinite recursion/cycle detection
   - A computed "Risk Score" (0-100) and Level (LOW/MEDIUM/HIGH/CRITICAL)
   Produces a mathematically verified `ImpactReport`.

4. **LLM Explainer (`graphlens.llm.explainer`)**:
   Takes the structured `ImpactReport` and injects it into a strict prompt template via the Gemini natively (`gemini-1.5-flash` or `gemini-1.5-pro`). It generates a human-friendly narrative split into:
   - **Impact Summary**: What changing this function affects.
   - **What To Watch Out For**: Specific risks based on the caller chains.
   - **Suggested Tests**: Which regression tests need to be written or run.

## Installation

GraphLens requires Python 3.10+. External dependencies include `networkx`, `click`, and `google-genai`.

```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate

# Install requirements
pip install networkx click google-genai pytest
```

## Usage

GraphLens provides a powerful Command-Line Interface (`cli.py`).

### 1. Standard Static Analysis (No LLM)
Run a fast, deterministic impact analysis on a function. It outputs a report with risk score, direct callers, and transitive dependencies.

```bash
python cli.py analyze <path-to-code> <target_function_name>
```

**Example:**
```bash
python cli.py analyze my_app/ auth_module.validate_token
```

### 2. AI-Powered Explanation (`--explain`)
Pass the `--explain` flag to invoke Gemini to read the statically verified report and translate it into a readable code-review summary.

> **Note**: You must export your `GEMINI_API_KEY` to use this feature.

```bash
export GEMINI_API_KEY="AIzaSy..."
python cli.py analyze my_app/ auth_module.validate_token --explain
```

## Testing

GraphLens includes a comprehensive, offline-first test suite (94+ passing tests) spanning all structural elements. 

The LLM module heavily utilizes a `MockExplainer` to ensure testing speed and reliability without consuming API credits unnecessarily. 

```bash
# Run the core deterministic test suite (No API key needed)
python -m pytest tests/ -v -m "not integration"

# Run the full suite including live Gemini API calls
export GEMINI_API_KEY="AIzaSy..."
python -m pytest tests/ -v -m "integration"
```

## Core Constraints and Philosophies

- **No Code Execution**: GraphLens is fully static. It's safe to run on untrusted or broken codebases.
- **Strictly Grounded (No Hallucinations)**: The LLM model is explicitly instructed (with a standard temperature config of `0.2`) to narrate only the structural facts it receives in its prompt context. It is strictly banned from inventing architectural behaviors.
- **Scalable**: Built heavily on optimized `networkx` graph representations, traversing deep software dependencies is extremely fast.
