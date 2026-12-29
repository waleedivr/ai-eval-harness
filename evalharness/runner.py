"""Run cases against providers and aggregate the results."""

from __future__ import annotations

import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .cases import EvalCase
from .metrics import (
    estimate_cost,
    evaluate_criteria,
    exact_match,
    keyword_hits,
    percentile,
    similarity,
    token_f1,
)
from .providers import Provider, ProviderError


def run_case(provider: Provider, case: EvalCase) -> Dict[str, Any]:
    """Ask one provider one case and score the answer."""
    started = time.perf_counter()
    error = None
    output = ""
    try:
        output = provider.complete(case.prompt, case) or ""
    except ProviderError as exc:
        error = str(exc)
    except Exception as exc:  # a broken provider must not kill the run
        error = f"{type(exc).__name__}: {exc}"
    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    hits = keyword_hits(output, case.keywords) if case.keywords else {"found": [], "missing": [], "recall": 1.0}
    metrics: Dict[str, Any] = {
        "output": output,
        "exact_match": exact_match(case.expected, output) if case.expected else None,
        "similarity": similarity(case.expected, output) if case.expected else None,
        "token_f1": token_f1(case.expected, output) if case.expected else None,
        "keyword_recall": hits["recall"] if case.keywords else None,
        "keyword_missing": hits["missing"],
        "latency_ms": latency_ms,
        "cost_usd": estimate_cost(
            case.prompt, output, provider.price_in_per_1k, provider.price_out_per_1k
        ),
    }

    if error:
        verdict = {"passed": False, "checks": [{"check": "provider call", "value": error, "passed": False}]}
    else:
        verdict = evaluate_criteria(case, metrics)

    return {
        "case_id": case.id,
        "provider": provider.name,
        "prompt": case.prompt,
        "expected": case.expected,
        "metrics": metrics,
        "criteria": verdict,
        "passed": bool(verdict["passed"]),
        "error": error,
        "tags": list(case.tags),
    }


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    return round(sum(numbers) / len(numbers), 4)


def summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate one provider's results."""
    latencies = [result["metrics"]["latency_ms"] for result in results]
    return {
        "cases": len(results),
        "passed": sum(1 for result in results if result["passed"]),
        "pass_rate": round(sum(1 for result in results if result["passed"]) / len(results), 4) if results else 0.0,
        "exact_match": _mean(result["metrics"]["exact_match"] for result in results),
        "similarity": _mean(result["metrics"]["similarity"] for result in results),
        "token_f1": _mean(result["metrics"]["token_f1"] for result in results),
        "keyword_recall": _mean(result["metrics"]["keyword_recall"] for result in results),
        "latency_p50_ms": percentile(latencies, 0.5),
        "latency_p95_ms": percentile(latencies, 0.95),
        "total_cost_usd": round(sum(result["metrics"]["cost_usd"] for result in results), 6),
        "errors": sum(1 for result in results if result["error"]),
    }


def run_suite(
    providers: Sequence[Provider],
    cases: Sequence[EvalCase],
    suite_name: str = "suite",
    progress: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run every case against every provider. Returns a report-ready dict."""
    all_results: List[Dict[str, Any]] = []
    summary: Dict[str, Dict[str, Any]] = {}

    for provider in providers:
        provider_results = []
        for index, case in enumerate(cases, start=1):
            result = run_case(provider, case)
            provider_results.append(result)
            all_results.append(result)
            if progress:
                status = "pass" if result["passed"] else "FAIL"
                progress(f"  [{provider.name}] {index}/{len(cases)} {case.id}: {status}")
        summary[provider.name] = summarize(provider_results)

    return {
        "suite": suite_name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "providers": [provider.describe() for provider in providers],
        "summary": summary,
        "results": all_results,
    }


def ranking(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Providers ordered by pass rate, then keyword recall, then similarity."""
    rows = []
    for name, stats in run["summary"].items():
        rows.append({"provider": name, **stats})
    rows.sort(
        key=lambda row: (
            -(row["pass_rate"] or 0),
            -(row["keyword_recall"] or 0),
            -(row["similarity"] or 0),
            row["latency_p50_ms"],
        )
    )
    for position, row in enumerate(rows, start=1):
        row["rank"] = position
    return rows
