"""Command line: python -m evalharness <command>."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .cases import CaseError, filter_cases, load_cases
from .providers import ProviderError, build_provider
from .report import markdown_report, to_json
from .runner import ranking, run_suite


def cmd_run(args) -> int:
    try:
        suite, cases = load_cases(args.cases)
    except CaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cases = filter_cases(cases, args.tag)
    if not cases:
        print("error: no cases matched the given tags", file=sys.stderr)
        return 2

    try:
        providers = [build_provider(spec) for spec in args.provider]
    except ProviderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"suite: {suite}")
    print(f"cases: {len(cases)}")
    print(f"providers: {', '.join(provider.name for provider in providers)}")
    run = run_suite(providers, cases, suite_name=suite, progress=print)

    print("\nranking (pass rate, then keyword recall, then similarity)")
    print(f"{'#':<3}{'provider':<18}{'pass':>10}{'similarity':>12}{'keywords':>10}{'p50 ms':>9}{'cost':>10}")
    for row in ranking(run):
        print(
            f"{row['rank']:<3}{row['provider']:<18}"
            f"{row['passed']}/{row['cases']:<8}"
            f"{(row['similarity'] or 0):>12.3f}"
            f"{(row['keyword_recall'] or 0):>10.3f}"
            f"{row['latency_p50_ms']:>9.1f}"
            f"{row['total_cost_usd']:>10.6f}"
        )

    if args.out:
        Path(args.out).write_text(markdown_report(run), encoding="utf-8")
        print(f"\nmarkdown report: {args.out}")
    if args.json_out:
        Path(args.json_out).write_text(to_json(run), encoding="utf-8")
        print(f"json results:    {args.json_out}")
    if not args.out and not args.json_out:
        print()
        print(markdown_report(run))

    failed = sum(1 for result in run["results"] if not result["passed"])
    return 0 if failed == 0 or args.allow_failures else 1


def cmd_validate(args) -> int:
    try:
        suite, cases = load_cases(args.cases)
    except CaseError as exc:
        print(f"invalid: {exc}", file=sys.stderr)
        return 2
    print(f"ok: {len(cases)} cases in suite '{suite}'")
    for case in cases:
        parts = []
        if case.expected:
            parts.append("expected")
        if case.keywords:
            parts.append(f"{len(case.keywords)} keywords")
        if case.tags:
            parts.append("tags: " + ",".join(case.tags))
        print(f"  - {case.id}: " + ", ".join(parts))
    return 0


def cmd_providers(_args) -> int:
    print("mock:good            perfect mock (returns the reference answer)")
    print("mock:degraded        weak mock (drops words and keywords)")
    print("mock:good@120        good mock with 120 ms simulated latency")
    print("openai:<model>       OpenAI-compatible API, key from OPENAI_API_KEY")
    print("openai:<model>@<url> same, against a custom base URL (Groq, Together, Ollama, vLLM)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalharness", description="Evaluate agent and model output quality.")
    parser.add_argument("--version", action="version", version=f"evalharness {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a case file against one or more providers")
    run.add_argument("--cases", required=True, help="Path to the case JSON file")
    run.add_argument("--provider", action="append", required=True, help="Provider spec, repeatable (mock:good, openai:gpt-4o-mini)")
    run.add_argument("--tag", action="append", help="Only run cases with this tag (repeatable)")
    run.add_argument("--out", help="Write a Markdown report here")
    run.add_argument("--json-out", help="Write the full results JSON here")
    run.add_argument("--allow-failures", action="store_true", help="Exit 0 even when cases fail")
    run.set_defaults(func=cmd_run)

    validate = sub.add_parser("validate", help="Check a case file without running anything")
    validate.add_argument("--cases", required=True)
    validate.set_defaults(func=cmd_validate)

    providers = sub.add_parser("providers", help="List provider specs")
    providers.set_defaults(func=cmd_providers)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
