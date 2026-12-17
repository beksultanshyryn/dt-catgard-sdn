"""Risk-aware response of DT-CATGARD (sections 2.4-2.5, Algorithm 1).

Level 1 — pre-verified templates; level 2 — NSGA-II policy synthesis in the
digital twin with knee selection (2.17); loop stability (2.18); controller
adapters; baselines and benchmark of table 3.5.
"""
from __future__ import annotations

from .adapter import AdapterError, ControllerAdapter, DryRunAdapter, RyuRestAdapter
from .baselines import BaselineResult, differential_evolution, greedy
from .benchmark import load_logs, run_benchmark, save_logs, summary_table
from .candidates import generate_candidates
from .context import FlowAggregate, LinkState, ResponseContext, Rule, SwitchState
from .engine import LOG_ONLY, SYNTHESIS, TEMPLATE, ResponseDecision, ResponseEngine
from .evaluator import Evaluation, PolicyEvaluator, evaluate_ground_truth, policy_rules
from .hypervolume import hypervolume, nondominated_mask
from .nsga2 import (NSGA2Result, constraint_dominates, crowding_distance, fast_nondominated_sort, knee_point,
                    run_nsga2, summarize)
from .rules import hard_conflict, match_flow, rule_to_json, soft_conflict
from .scenarios import make_context
from .stability import RollbackCheck, RollbackMonitor, StabilityController
from .templates import TEMPLATE_LIBRARY, TemplateResult, select_template

__all__ = [
    "AdapterError", "ControllerAdapter", "DryRunAdapter", "RyuRestAdapter",
    "BaselineResult", "differential_evolution", "greedy",
    "load_logs", "run_benchmark", "save_logs", "summary_table",
    "generate_candidates",
    "FlowAggregate", "LinkState", "ResponseContext", "Rule", "SwitchState",
    "LOG_ONLY", "SYNTHESIS", "TEMPLATE", "ResponseDecision", "ResponseEngine",
    "Evaluation", "PolicyEvaluator", "evaluate_ground_truth", "policy_rules",
    "hypervolume", "nondominated_mask",
    "NSGA2Result", "constraint_dominates", "crowding_distance", "fast_nondominated_sort", "knee_point",
    "run_nsga2", "summarize",
    "hard_conflict", "match_flow", "rule_to_json", "soft_conflict",
    "make_context",
    "RollbackCheck", "RollbackMonitor", "StabilityController",
    "TEMPLATE_LIBRARY", "TemplateResult", "select_template",
]
