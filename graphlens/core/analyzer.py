"""
graphlens/core/analyzer.py

Takes a CallGraph and a target function, and produces a structured ImpactReport.

The ImpactReport contains:
  - Direct callers / callees
  - Transitive callers (the "blast radius")
  - A risk level: LOW / MEDIUM / HIGH / CRITICAL
  - A risk score (0–100)
  - Cycle warnings if the target is inside a recursive chain
  - A structured summary ready to be handed to the LLM

No LLM calls happen here — this module is purely deterministic.
"""

from dataclasses import dataclass
from enum import Enum

from graphlens.core.graph import CallGraph, NodeMeta


# ── Risk levels ───────────────────────────────────────────────────────────────

class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


# ── Report data structures ────────────────────────────────────────────────────

@dataclass
class AffectedFunction:
    """One function in the blast radius."""
    node_id: str
    qualified_name: str
    file_path: str
    lineno: int
    depth: int          # hop count from target (1 = direct caller)


@dataclass
class ImpactReport:
    """
    Full impact analysis for a single target function.
    This is the structured output passed to the LLM explainer.
    """
    # Target
    target_node_id: str
    target_name: str
    target_file: str
    target_lineno: int

    # Relationships
    direct_callers: list[AffectedFunction]
    direct_callees: list[AffectedFunction]
    transitive_callers: list[AffectedFunction]   # all callers, depth > 1

    # Risk
    risk_level: RiskLevel
    risk_score: int                              # 0–100
    risk_reasons: list[str]                      # human-readable reasons

    # Warnings
    in_cycle: bool
    cycle_members: list[str]                     # qualified names in the cycle

    # Metadata
    analysis_depth: int
    total_affected: int                          # direct + transitive callers

    def all_callers(self) -> list[AffectedFunction]:
        """Direct + transitive callers sorted by depth then name."""
        all_ = self.direct_callers + self.transitive_callers
        return sorted(all_, key=lambda f: (f.depth, f.qualified_name))

    def to_llm_context(self) -> str:
        """
        Serialises the report into a compact, structured text block
        for injection into the LLM prompt.
        Everything the LLM says must be grounded in this context.
        """
        lines = [
            "=== GRAPHLENS STATIC ANALYSIS REPORT ===",
            f"Target function : {self.target_name}",
            f"File            : {self.target_file}  (line {self.target_lineno})",
            f"Risk level      : {self.risk_level.value}  (score {self.risk_score}/100)",
            f"Total affected  : {self.total_affected} function(s) depend on this target",
            "",
        ]

        if self.in_cycle:
            lines.append(
                "⚠ CYCLE DETECTED — target is part of a recursive chain:")
            lines.append(f"  Members: {', '.join(self.cycle_members)}")
            lines.append("")

        lines.append("Risk reasons:")
        for r in self.risk_reasons:
            lines.append(f"  • {r}")
        lines.append("")

        if self.direct_callers:
            lines.append(f"Direct callers ({len(self.direct_callers)}):")
            for fn in self.direct_callers:
                lines.append(
                    f"  [depth 1] {fn.qualified_name}  ({fn.file_path}:{fn.lineno})")
            lines.append("")

        if self.direct_callees:
            lines.append(
                f"Direct callees / dependencies ({len(self.direct_callees)}):")
            for fn in self.direct_callees:
                lines.append(
                    f"  → {fn.qualified_name}  ({fn.file_path}:{fn.lineno})")
            lines.append("")

        if self.transitive_callers:
            lines.append(
                f"Transitive callers ({len(self.transitive_callers)}):")
            for fn in sorted(self.transitive_callers, key=lambda f: f.depth):
                lines.append(
                    f"  [depth {fn.depth}] {fn.qualified_name}  ({fn.file_path}:{fn.lineno})"
                )
            lines.append("")

        lines.append("=== END OF REPORT ===")
        return "\n".join(lines)


# ── Analyzer ──────────────────────────────────────────────────────────────────

class ImpactAnalyzer:
    """
    Analyses the impact of changing a target function.

    Usage:
        analyzer = ImpactAnalyzer(call_graph, max_depth=5)
        report   = analyzer.analyze("validate_token")
        # or by node_id:
        report   = analyzer.analyze_node("auth.py::Auth.validate_token")
    """

    # Risk score weights
    _W_DIRECT = 5    # per direct caller
    _W_TRANSITIVE = 2    # per transitive caller
    _W_CYCLE = 20   # flat penalty for being in a cycle
    _W_DEEP = 10   # bonus if blast radius reaches depth >= 3

    def __init__(self, call_graph: CallGraph, max_depth: int = 5):
        self.cg = call_graph
        self.max_depth = max_depth

    def analyze(self, name: str) -> ImpactReport:
        """
        Find a function by name (partial, case-insensitive) and analyse it.
        Raises ValueError if the name matches zero or more than one function.
        """
        matches = self.cg.find_node(name)
        # Filter out unresolved stubs
        matches = [m for m in matches if not m.startswith("unresolved::")]

        if not matches:
            raise ValueError(
                f"No function matching '{name}' found in the graph. "
                f"Available functions: {self._available_names()[:10]}"
            )
        if len(matches) > 1:
            names = [self.cg.get_node_meta(m).qualified_name for m in matches]
            raise ValueError(
                f"Ambiguous name '{name}' — matches: {names}. "
                f"Use analyze_node() with a full node_id instead."
            )
        return self.analyze_node(matches[0])

    def analyze_node(self, node_id: str) -> ImpactReport:
        """
        Analyse a specific node by its full node_id.
        Raises ValueError if the node doesn't exist.
        """
        if node_id not in self.cg.G:
            raise ValueError(f"Node '{node_id}' not in graph.")

        meta: NodeMeta = self.cg.get_node_meta(node_id)
        if meta is None:
            raise ValueError(
                f"Node '{node_id}' has no metadata (unresolved stub).")

        # ── Direct relationships ──────────────────────────────────────
        direct_caller_ids = self.cg.direct_callers(node_id)
        direct_callee_ids = self.cg.direct_callees(node_id)

        direct_callers = self._to_affected(direct_caller_ids, depth=1)
        direct_callees = self._to_affected(direct_callee_ids, depth=1)

        # ── Transitive callers ────────────────────────────────────────
        all_caller_map = self.cg.transitive_callers(
            node_id, max_depth=self.max_depth)
        # Separate depth-1 (already captured) from deeper ones
        transitive_map = {n: d for n, d in all_caller_map.items() if d > 1}
        transitive_callers = self._to_affected_from_map(transitive_map)

        # ── Cycle detection ───────────────────────────────────────────
        in_cycle = False
        cycle_members: list[str] = []
        for cycle in self.cg.cycles():
            if node_id in cycle:
                in_cycle = True
                cycle_members = [
                    self.cg.get_node_meta(n).qualified_name
                    for n in cycle
                    if self.cg.get_node_meta(n)
                ]
                break

        # ── Risk scoring ──────────────────────────────────────────────
        total_affected = len(direct_callers) + len(transitive_callers)
        risk_score, risk_reasons = self._compute_risk(
            direct_callers=direct_callers,
            transitive_callers=transitive_callers,
            in_cycle=in_cycle,
            all_caller_map=all_caller_map,
        )
        risk_level = _score_to_level(risk_score)

        return ImpactReport(
            target_node_id=node_id,
            target_name=meta.qualified_name,
            target_file=meta.file_path,
            target_lineno=meta.lineno,
            direct_callers=direct_callers,
            direct_callees=direct_callees,
            transitive_callers=transitive_callers,
            risk_level=risk_level,
            risk_score=min(risk_score, 100),
            risk_reasons=risk_reasons,
            in_cycle=in_cycle,
            cycle_members=cycle_members,
            analysis_depth=self.max_depth,
            total_affected=total_affected,
        )

    # ── Risk computation ──────────────────────────────────────────────────────

    def _compute_risk(
        self,
        direct_callers: list[AffectedFunction],
        transitive_callers: list[AffectedFunction],
        in_cycle: bool,
        all_caller_map: dict[str, int],
    ) -> tuple[int, list[str]]:

        score = 0
        reasons = []

        n_direct = len(direct_callers)
        n_trans = len(transitive_callers)
        max_depth_seen = max(all_caller_map.values(), default=0)

        # Direct caller contribution
        score += n_direct * self._W_DIRECT
        if n_direct > 0:
            reasons.append(
                f"{n_direct} function(s) directly call this — "
                f"any signature change will break them immediately."
            )

        # Transitive caller contribution
        score += n_trans * self._W_TRANSITIVE
        if n_trans > 0:
            reasons.append(
                f"{n_trans} additional function(s) depend on this transitively "
                f"(up to depth {max_depth_seen})."
            )

        # Deep blast radius bonus
        if max_depth_seen >= 3:
            score += self._W_DEEP
            reasons.append(
                f"Blast radius reaches depth {max_depth_seen} — "
                f"changes propagate far through the call chain."
            )

        # Cycle penalty
        if in_cycle:
            score += self._W_CYCLE
            reasons.append(
                "This function is part of a recursive cycle — "
                "changes may cause infinite-loop regressions."
            )

        # No callers — lowest risk
        if n_direct == 0 and n_trans == 0:
            reasons.append(
                "No callers found — this function appears to be a leaf or entry point.")

        return score, reasons

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _to_affected(self, node_ids: list[str], depth: int) -> list[AffectedFunction]:
        result = []
        for nid in node_ids:
            if nid.startswith("unresolved::"):
                continue
            meta = self.cg.get_node_meta(nid)
            if meta:
                result.append(AffectedFunction(
                    node_id=nid,
                    qualified_name=meta.qualified_name,
                    file_path=meta.file_path,
                    lineno=meta.lineno,
                    depth=depth,
                ))
        return result

    def _to_affected_from_map(self, depth_map: dict[str, int]) -> list[AffectedFunction]:
        result = []
        for nid, depth in depth_map.items():
            if nid.startswith("unresolved::"):
                continue
            meta = self.cg.get_node_meta(nid)
            if meta:
                result.append(AffectedFunction(
                    node_id=nid,
                    qualified_name=meta.qualified_name,
                    file_path=meta.file_path,
                    lineno=meta.lineno,
                    depth=depth,
                ))
        return result

    def _available_names(self) -> list[str]:
        return [
            self.cg.get_node_meta(n).qualified_name
            for n in self.cg.all_functions()
            if self.cg.get_node_meta(n)
        ]


# ── Risk level thresholds ─────────────────────────────────────────────────────

def _score_to_level(score: int) -> RiskLevel:
    if score >= 60:
        return RiskLevel.CRITICAL
    if score >= 35:
        return RiskLevel.HIGH
    if score >= 15:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW
