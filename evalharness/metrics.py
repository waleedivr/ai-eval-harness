"""Scoring functions.

Every metric here answers a question you can defend to someone else:

- exact match: is the answer the same once case and whitespace are ignored?
- similarity: how close is it, character by character (difflib ratio)?
- token F1: how much of the wording overlaps, as a harmonic mean of precision and recall?
- keyword recall: did it say the things that had to be said (numbers, dates, policy terms)?
- latency and cost: what did the answer cost in time and money?

Nothing here is a judge model. These are cheap, reproducible checks that catch
regressions in a prompt, a model version or an agent loop.
"""

from __future__ import annotations

import math
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Sequence

# Keep letters (Latin and Arabic), digits and underscores; everything else becomes a space.
PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06ff]", re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace, normalize Unicode."""
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = PUNCT_RE.sub(" ", text.lower())
    return WHITESPACE_RE.sub(" ", text).strip()


def tokens(text: str) -> List[str]:
    return WORD_RE.findall(normalize_text(text))


def exact_match(expected: str, actual: str) -> bool:
    return normalize_text(expected) == normalize_text(actual)


def similarity(expected: str, actual: str) -> float:
    """Character-level similarity in 0..1 (difflib ratio on normalized text)."""
    left, right = normalize_text(expected), normalize_text(actual)
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return round(SequenceMatcher(None, left, right).ratio(), 4)


def token_f1(expected: str, actual: str) -> float:
    """Harmonic mean of token precision and recall, in 0..1."""
    expected_tokens = tokens(expected)
    actual_tokens = tokens(actual)
    if not expected_tokens or not actual_tokens:
        return 0.0
    common = 0
    remaining = list(actual_tokens)
    for token in expected_tokens:
        if token in remaining:
            remaining.remove(token)
            common += 1
    if common == 0:
        return 0.0
    precision = common / len(actual_tokens)
    recall = common / len(expected_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def keyword_hits(actual: str, keywords: Sequence[str]) -> Dict[str, Any]:
    """Which required keywords the answer contains (case-insensitive substring match)."""
    haystack = normalize_text(actual)
    found, missing = [], []
    for keyword in keywords:
        needle = normalize_text(keyword)
        (found if needle and needle in haystack else missing).append(keyword)
    total = len(keywords)
    return {
        "found": found,
        "missing": missing,
        "recall": round(len(found) / total, 4) if total else 1.0,
    }


def estimate_tokens(text: str) -> int:
    """Rough token count: ~1.3 tokens per whitespace word, never below 1 for real text."""
    words = len(str(text or "").split())
    if words == 0:
        return 0
    return max(1, math.ceil(words * 1.3))


def estimate_cost(prompt: str, output: str, price_in_per_1k: float = 0.0, price_out_per_1k: float = 0.0) -> float:
    """Estimated cost in USD from token estimates and the provider's per-1k prices."""
    cost = estimate_tokens(prompt) / 1000 * price_in_per_1k
    cost += estimate_tokens(output) / 1000 * price_out_per_1k
    return round(cost, 6)


def percentile(values: Iterable[float], fraction: float) -> float:
    """Nearest-rank percentile, no numpy."""
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return round(ordered[0], 2)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(ordered[index], 2)


def evaluate_criteria(case, metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Apply a case's thresholds and return a pass/fail with the reason for each check."""
    criteria = case.resolved_criteria()
    checks: List[Dict[str, Any]] = []

    min_similarity = criteria.get("min_similarity")
    if case.expected and min_similarity is not None:
        checks.append(
            {
                "check": f"similarity >= {min_similarity}",
                "value": metrics["similarity"],
                "passed": metrics["similarity"] >= float(min_similarity),
            }
        )

    min_recall = criteria.get("min_keyword_recall")
    if case.keywords and min_recall is not None:
        checks.append(
            {
                "check": f"keyword_recall >= {min_recall}",
                "value": metrics["keyword_recall"],
                "passed": metrics["keyword_recall"] >= float(min_recall),
            }
        )

    must_include = criteria.get("must_include") or []
    if must_include:
        hits = keyword_hits(metrics.get("output", ""), must_include)
        checks.append(
            {
                "check": "must_include: " + ", ".join(must_include),
                "value": hits["recall"],
                "passed": not hits["missing"],
            }
        )

    exact = criteria.get("exact")
    if exact:
        checks.append({"check": "exact match", "value": metrics["exact_match"], "passed": bool(metrics["exact_match"])})

    max_latency = criteria.get("max_latency_ms")
    if max_latency is not None:
        checks.append(
            {
                "check": f"latency_ms <= {max_latency}",
                "value": metrics["latency_ms"],
                "passed": metrics["latency_ms"] <= float(max_latency),
            }
        )

    passed = all(check["passed"] for check in checks) if checks else metrics["similarity"] >= 0.5
    return {"passed": passed, "checks": checks}
