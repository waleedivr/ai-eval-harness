import json
import tempfile
import unittest
from pathlib import Path

from evalharness.cases import CaseError, EvalCase, filter_cases, load_cases


class CaseLoadingTests(unittest.TestCase):
    def write(self, payload) -> Path:
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(payload, handle, ensure_ascii=False)
        handle.close()
        return Path(handle.name)

    def test_load_object_with_suite(self):
        path = self.write(
            {"suite": "demo", "cases": [{"id": "a", "prompt": "q", "expected": "e", "keywords": ["k"]}]}
        )
        suite, cases = load_cases(path)
        self.assertEqual(suite, "demo")
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].id, "a")
        self.assertEqual(cases[0].keywords, ["k"])

    def test_load_bare_list(self):
        path = self.write([{"id": "a", "prompt": "q", "keywords": ["k"]}])
        suite, cases = load_cases(path)
        self.assertEqual(suite, path.stem)
        self.assertEqual(len(cases), 1)

    def test_missing_required_fields(self):
        for payload in (
            [{"prompt": "q", "expected": "e"}],
            [{"id": "a", "expected": "e"}],
            [{"id": "a", "prompt": "q"}],
        ):
            with self.assertRaises(CaseError):
                load_cases(self.write(payload))

    def test_duplicate_ids(self):
        path = self.write([{"id": "a", "prompt": "q", "expected": "e"}, {"id": "a", "prompt": "q2", "expected": "e"}])
        with self.assertRaises(CaseError):
            load_cases(path)

    def test_bad_json_and_missing_file(self):
        bad = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        bad.write("{not json")
        bad.close()
        with self.assertRaises(CaseError):
            load_cases(bad.name)
        with self.assertRaises(CaseError):
            load_cases("/nonexistent/cases.json")

    def test_extra_fields_land_in_metadata(self):
        path = self.write([{"id": "a", "prompt": "q", "expected": "e", "mock": {"good": "x"}}])
        _, cases = load_cases(path)
        self.assertEqual(cases[0].metadata["mock"]["good"], "x")

    def test_resolved_criteria_merges_defaults(self):
        case = EvalCase(id="a", prompt="q", expected="e", criteria={"min_similarity": 0.9})
        resolved = case.resolved_criteria()
        self.assertEqual(resolved["min_similarity"], 0.9)
        self.assertIn("min_keyword_recall", resolved)

    def test_filter_by_tags(self):
        cases = [EvalCase(id="a", prompt="q", expected="e", tags=["x"]), EvalCase(id="b", prompt="q", expected="e", tags=["y"])]
        self.assertEqual([case.id for case in filter_cases(cases, ["x"])], ["a"])
        self.assertEqual(len(filter_cases(cases, [])), 2)


if __name__ == "__main__":
    unittest.main()
