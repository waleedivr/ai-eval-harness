"""Loading and validating evaluation cases.

A case file is JSON, either a bare list of cases or an object with a suite name:

    {
      "suite": "support-baseline",
      "cases": [
        {
          "id": "refund-window",
          "prompt": "How long do I have to return an item?",
          "expected": "You can return any item within 30 days of delivery.",
          "keywords": ["30 days", "return"],
          "criteria": {"min_similarity": 0.6, "min_keyword_recall": 1.0},
          "tags": ["policy"]
        }
      ]
    }

Only `id` and `prompt` are required. `expected` enables similarity scoring,
`keywords` enables keyword recall, and `criteria` overrides the default pass
thresholds for that case.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_CRITERIA = {"min_similarity": 0.5, "min_keyword_recall": 0.6}


class CaseError(ValueError):
    """A case file that cannot be used as written."""


@dataclass
class EvalCase:
    id: str
    prompt: str
    expected: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    criteria: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def resolved_criteria(self) -> Dict[str, Any]:
        resolved = dict(DEFAULT_CRITERIA)
        resolved.update(self.criteria or {})
        return resolved

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "expected": self.expected,
            "keywords": list(self.keywords),
            "criteria": dict(self.criteria),
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
        }


def _coerce(raw: Dict[str, Any], index: int) -> EvalCase:
    if not isinstance(raw, dict):
        raise CaseError(f"case #{index + 1} is not an object")
    case_id = str(raw.get("id") or "").strip()
    prompt = str(raw.get("prompt") or "").strip()
    if not case_id:
        raise CaseError(f"case #{index + 1} has no id")
    if not prompt:
        raise CaseError(f"case '{case_id}' has no prompt")

    expected = raw.get("expected")
    if expected is not None and not isinstance(expected, str):
        raise CaseError(f"case '{case_id}': expected must be a string")

    keywords = raw.get("keywords") or []
    if not isinstance(keywords, list) or not all(isinstance(word, str) for word in keywords):
        raise CaseError(f"case '{case_id}': keywords must be a list of strings")

    criteria = raw.get("criteria") or {}
    if not isinstance(criteria, dict):
        raise CaseError(f"case '{case_id}': criteria must be an object")

    tags = raw.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise CaseError(f"case '{case_id}': tags must be a list of strings")

    if not expected and not keywords:
        raise CaseError(f"case '{case_id}' needs an expected answer, keywords, or both")

    known = set(raw) - {"id", "prompt", "expected", "keywords", "criteria", "tags", "metadata"}
    metadata = dict(raw.get("metadata") or {})
    for key in known:
        metadata[key] = raw[key]

    return EvalCase(
        id=case_id,
        prompt=prompt,
        expected=expected,
        keywords=list(keywords),
        criteria=dict(criteria),
        tags=list(tags),
        metadata=metadata,
    )


def load_cases(path: Path | str) -> Tuple[str, List[EvalCase]]:
    """Load a case file. Returns (suite_name, cases)."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CaseError(f"case file not found: {path}")
    except json.JSONDecodeError as exc:
        raise CaseError(f"invalid JSON in {path}: {exc}")

    if isinstance(payload, dict):
        suite = str(payload.get("suite") or path.stem)
        raw_cases = payload.get("cases")
    elif isinstance(payload, list):
        suite = path.stem
        raw_cases = payload
    else:
        raise CaseError("case file must contain a list or an object with a 'cases' list")

    if not isinstance(raw_cases, list) or not raw_cases:
        raise CaseError("case file contains no cases")

    cases = [_coerce(raw, index) for index, raw in enumerate(raw_cases)]
    ids = [case.id for case in cases]
    duplicates = {case_id for case_id in ids if ids.count(case_id) > 1}
    if duplicates:
        raise CaseError("duplicate case id(s): " + ", ".join(sorted(duplicates)))
    return suite, cases


def filter_cases(cases: Sequence[EvalCase], tags: Optional[Sequence[str]] = None) -> List[EvalCase]:
    if not tags:
        return list(cases)
    wanted = set(tags)
    return [case for case in cases if wanted & set(case.tags)]
