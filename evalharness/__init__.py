"""evalharness - measure agent and model output quality with plain Python."""

from .cases import EvalCase, load_cases, CaseError
from .metrics import (
    exact_match,
    similarity,
    token_f1,
    keyword_hits,
    estimate_cost,
    evaluate_criteria,
)
from .providers import MockProvider, CallableProvider, OpenAICompatibleProvider, build_provider
from .runner import run_case, run_suite
from .report import markdown_report, to_json

__all__ = [
    "EvalCase",
    "load_cases",
    "CaseError",
    "exact_match",
    "similarity",
    "token_f1",
    "keyword_hits",
    "estimate_cost",
    "evaluate_criteria",
    "MockProvider",
    "CallableProvider",
    "OpenAICompatibleProvider",
    "build_provider",
    "run_case",
    "run_suite",
    "markdown_report",
    "to_json",
]
__version__ = "1.0.0"
