"""Markdown and JSON reports."""

from __future__ import annotations

import json
from typing import Any, Dict, List


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if value != 0 and abs(value) < 0.001:
            return f"{value:.6f}"
        return f"{value:.{digits}f}"
    return str(value)


def _cell(text: Any, limit: int = 90) -> str:
    flat = " ".join(str(text).split())
    if len(flat) > limit:
        flat = flat[: limit - 1] + "…"
    return flat.replace("|", "\\|")


def markdown_report(run: Dict[str, Any], max_failures: int = 20) -> str:
    """A report you can commit, paste in a PR or send to a teammate."""
    lines: List[str] = []
    lines.append(f"# Evaluation report: {run['suite']}")
    lines.append("")
    lines.append(f"Generated: {run['generated_at']}")
    lines.append(f"Cases per provider: {len({r['case_id'] for r in run['results']})}")
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append("| Provider | Model | Pass rate | Exact | Similarity | Token F1 | Keyword recall | p50 ms | p95 ms | Cost (USD) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    models = {provider["name"]: provider["model"] for provider in run["providers"]}
    for name, stats in run["summary"].items():
        lines.append(
            "| {name} | {model} | {passed}/{cases} ({rate}) | {exact} | {sim} | {f1} | {kw} | {p50} | {p95} | {cost} |".format(
                name=name,
                model=_cell(models.get(name, ""), 30),
                passed=stats["passed"],
                cases=stats["cases"],
                rate=f"{stats['pass_rate'] * 100:.0f}%",
                exact=_fmt(stats["exact_match"]),
                sim=_fmt(stats["similarity"]),
                f1=_fmt(stats["token_f1"]),
                kw=_fmt(stats["keyword_recall"]),
                p50=_fmt(stats["latency_p50_ms"], 1),
                p95=_fmt(stats["latency_p95_ms"], 1),
                cost=_fmt(stats["total_cost_usd"], 6),
            )
        )
    lines.append("")

    lines.append("## Per-case results")
    lines.append("")
    lines.append("| Case | Provider | Pass | Similarity | Keyword recall | Latency ms | Answer |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for result in run["results"]:
        lines.append(
            "| {case} | {provider} | {passed} | {sim} | {kw} | {latency} | {answer} |".format(
                case=result["case_id"],
                provider=result["provider"],
                passed="yes" if result["passed"] else "**no**",
                sim=_fmt(result["metrics"]["similarity"]),
                kw=_fmt(result["metrics"]["keyword_recall"]),
                latency=_fmt(result["metrics"]["latency_ms"], 1),
                answer=_cell(result["metrics"]["output"], 70),
            )
        )
    lines.append("")

    failures = [result for result in run["results"] if not result["passed"]]
    lines.append(f"## Failures ({len(failures)})")
    lines.append("")
    if not failures:
        lines.append("None.")
    else:
        for result in failures[:max_failures]:
            lines.append(f"### `{result['case_id']}` on {result['provider']}")
            lines.append("")
            lines.append(f"- Prompt: {_cell(result['prompt'], 200)}")
            if result["expected"]:
                lines.append(f"- Expected: {_cell(result['expected'], 200)}")
            lines.append(f"- Got: {_cell(result['metrics']['output'], 300)}")
            if result["error"]:
                lines.append(f"- Error: {result['error']}")
            for check in result["criteria"]["checks"]:
                if not check["passed"]:
                    lines.append(f"- Failed check: {check['check']} (got {check['value']})")
            if result["metrics"].get("keyword_missing"):
                lines.append(f"- Missing keywords: {', '.join(result['metrics']['keyword_missing'])}")
            lines.append("")
        if len(failures) > max_failures:
            lines.append(f"...and {len(failures) - max_failures} more.")
    lines.append("")
    return "\n".join(lines)


def to_json(run: Dict[str, Any]) -> str:
    return json.dumps(run, ensure_ascii=False, indent=2, default=str)
