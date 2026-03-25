"""
graphlens/llm/explainer.py

Calls the Gemini API to generate a natural-language explanation
of an ImpactReport produced by the analyzer.

Key design constraint:
  The LLM receives ONLY the structured graph context (report.to_llm_context()).
  It is explicitly instructed NOT to reason beyond what the graph says.
  This is what separates GraphLens from plain ChatGPT/Copilot — the LLM
  can only narrate facts the static analysis already verified.

Usage:
    explainer = GeminiExplainer(api_key="YOUR_KEY")
    result    = explainer.explain(report)
    print(result.explanation)
    print(result.suggested_tests)
"""

import os
import textwrap
import time
from dataclasses import dataclass, field

from graphlens.core.analyzer import ImpactReport, RiskLevel


# ── Lazy import for google-genai ──────────────────────────────────────────────
# Only loaded when GeminiExplainer is instantiated.
# This allows MockExplainer to work without the SDK installed.

_genai = None
_types = None


def _ensure_genai():
    """Import google-genai on first use."""
    global _genai, _types
    if _genai is None:
        try:
            from google import genai
            from google.genai import types
            _genai = genai
            _types = types
        except ImportError:
            raise ImportError(
                "google-genai is required for GeminiExplainer.\n"
                "Install it with:  pip install google-genai\n"
                "Or use --mock-llm to skip the real API."
            )
    return _genai, _types


# ── Output structure ──────────────────────────────────────────────────────────

@dataclass
class ExplanationResult:
    """Structured output from the LLM explanation step."""
    explanation: str            # Main natural-language explanation
    suggested_tests: list[str]  # Test cases the LLM recommends writing
    change_warnings: list[str]  # Specific things to watch out for
    raw_response: str           # Full raw text from Gemini (for debugging)
    model_used: str
    prompt_tokens_est: int      # Rough estimate for paper reporting


# ── Prompt templates ──────────────────────────────────────────────────────────

_SYSTEM_INSTRUCTION = textwrap.dedent("""\
    You are GraphLens, a precise code-review assistant.

    Your job is to explain the impact of changing a function based SOLELY
    on the static analysis report provided. You must not invent dependencies,
    callers, or behaviours that are not present in the report.

    Rules:
    1. Every claim you make must be traceable to a fact in the report.
    2. If the report says a function has 3 direct callers, say 3 — not "several".
    3. Never say "might", "could possibly", or "perhaps" about structural facts.
       Those are in the graph and are certain. Use "might" only for behavioural
       effects (e.g. "this might cause incorrect auth if the return type changes").
    4. Be concise. Developers are busy.
    5. Format your response in exactly three sections using these headers:
       ## Impact Summary
       ## What To Watch Out For
       ## Suggested Tests
""")

_USER_PROMPT_TEMPLATE = textwrap.dedent("""\
    Here is the static analysis report for the function under review:

    {graph_context}

    Using only the information above, provide:

    ## Impact Summary
    A 3–5 sentence explanation of what changing this function will affect
    and why. Reference specific caller names and depths from the report.

    ## What To Watch Out For
    A bullet list of concrete risks or edge cases a developer should check
    before making changes. Ground each point in the report data.

    ## Suggested Tests
    A bullet list of specific test cases that should be written or run
    to verify a change to this function is safe. Be specific — name the callers that need regression tests.
""")


# ── Explainer ─────────────────────────────────────────────────────────────────

class GeminiExplainer:
    """
    Wraps the Gemini API for graph-grounded code explanation.

    Usage:
        explainer = GeminiExplainer(api_key="...")
        result    = explainer.explain(impact_report)

    The api_key can also be set via the GEMINI_API_KEY environment variable.
    If both are provided, the constructor argument takes priority.
    """

    DEFAULT_MODEL = "gemini-2.0-flash"    # fast + cheap for dev; swap to gemini-2.0-pro for paper

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Gemini API key not provided. "
                "Pass api_key= or set the GEMINI_API_KEY environment variable."
            )

        self.model_name = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._client = _ensure_genai()[0].Client(api_key=resolved_key)

    def explain(self, report: ImpactReport, rag_context: str | None = None) -> ExplanationResult:
        """
        Generate a grounded explanation for the given ImpactReport.
        Retries on transient API errors up to max_retries times.
        Raises RuntimeError if all retries fail.

        If rag_context is provided, it replaces the default report context
        with RAG-enhanced context from the retriever.
        """
        graph_context = rag_context or report.to_llm_context()
        prompt = _USER_PROMPT_TEMPLATE.format(graph_context=graph_context)

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=_ensure_genai()[1].GenerateContentConfig(
                        system_instruction=_SYSTEM_INSTRUCTION,
                        temperature=0.2,
                    ),
                )
                raw_text = response.text
                return self._parse_response(raw_text, prompt, graph_context)
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)

        raise RuntimeError(
            f"Gemini API call failed after {self.max_retries} attempts. "
            f"Last error: {last_error}"
        )

    # ── Response parser ───────────────────────────────────────────────────────

    def _parse_response(
        self,
        raw_text: str,
        prompt: str,
        graph_context: str,
    ) -> ExplanationResult:
        """
        Splits the raw Gemini response into the three expected sections.
        Falls back gracefully if the model doesn't follow the format exactly.
        """
        sections = _split_sections(raw_text)

        explanation    = sections.get("Impact Summary", raw_text).strip()
        warnings_text  = sections.get("What To Watch Out For", "")
        tests_text     = sections.get("Suggested Tests", "")

        change_warnings = _extract_bullets(warnings_text)
        suggested_tests = _extract_bullets(tests_text)

        # Rough token estimate: ~4 chars per token
        prompt_tokens_est = len(prompt) // 4

        return ExplanationResult(
            explanation=explanation,
            suggested_tests=suggested_tests,
            change_warnings=change_warnings,
            raw_response=raw_text,
            model_used=self.model_name,
            prompt_tokens_est=prompt_tokens_est,
        )


# ── Parsing helpers ───────────────────────────────────────────────────────────

def _split_sections(text: str) -> dict[str, str]:
    """
    Splits a markdown-formatted response into named sections.
    Handles both '## Section Name' and '**Section Name**' formats.
    """
    import re
    sections: dict[str, str] = {}
    current_title = None
    current_lines: list[str] = []

    for line in text.splitlines():
        # Match ## Header or **Header**
        header_match = re.match(r"^#{1,3}\s+(.+)$", line.strip())
        bold_match   = re.match(r"^\*\*(.+)\*\*\s*$", line.strip())
        match = header_match or bold_match

        if match:
            if current_title is not None:
                sections[current_title] = "\n".join(current_lines).strip()
            current_title = match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_title is not None:
        sections[current_title] = "\n".join(current_lines).strip()

    return sections


def _extract_bullets(text: str) -> list[str]:
    """
    Extracts bullet-point items from a text block.
    Handles '-', '*', and '•' prefixes. Skips empty lines.
    """
    import re
    items = []
    for line in text.splitlines():
        stripped = line.strip()
        match = re.match(r"^[-*•]\s+(.+)$", stripped)
        if match:
            items.append(match.group(1).strip())
        elif stripped and not re.match(r"^#{1,3}\s", stripped):
            # Include non-empty, non-header lines as plain items too
            if len(stripped) > 10:   # skip very short fragments
                items.append(stripped)
    return items


# ── Offline / mock mode for testing ──────────────────────────────────────────

class MockExplainer:
    """
    Drop-in replacement for GeminiExplainer that returns deterministic
    responses without making any API calls.

    Used in unit tests and CI environments where no API key is available.
    """

    def explain(self, report: ImpactReport, rag_context: str | None = None) -> ExplanationResult:
        callers = report.all_callers()
        caller_names = ", ".join(f.qualified_name for f in callers[:3])
        if len(callers) > 3:
            caller_names += f" and {len(callers) - 3} more"

        explanation = (
            f"`{report.target_name}` has a risk level of {report.risk_level.value} "
            f"(score {report.risk_score}/100). "
            f"{report.total_affected} function(s) depend on it. "
        )
        if caller_names:
            explanation += f"Direct and transitive callers include: {caller_names}."
        if report.in_cycle:
            explanation += " WARNING: this function is part of a recursive cycle."

        warnings = [r for r in report.risk_reasons]
        tests = [
            f"Regression test for {f.qualified_name}" for f in report.direct_callers
        ]

        return ExplanationResult(
            explanation=explanation,
            suggested_tests=tests,
            change_warnings=warnings,
            raw_response="[MockExplainer — no API call made]",
            model_used="mock",
            prompt_tokens_est=0,
        )
