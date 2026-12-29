import unittest

from evalharness.cases import EvalCase
from evalharness.metrics import (
    estimate_cost,
    estimate_tokens,
    evaluate_criteria,
    exact_match,
    keyword_hits,
    normalize_text,
    percentile,
    similarity,
    token_f1,
)


class MetricTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_text("  Hello,   World!  "), "hello world")

    def test_exact_match_ignores_case_and_punctuation(self):
        self.assertTrue(exact_match("30 days.", "30 DAYS"))
        self.assertFalse(exact_match("30 days", "30 day"))

    def test_similarity_bounds(self):
        self.assertEqual(similarity("abc", "abc"), 1.0)
        self.assertEqual(similarity("abc", "xyz"), 0.0)
        self.assertGreater(similarity("refund within 30 days", "refund within 31 days"), 0.8)
        self.assertEqual(similarity("", ""), 1.0)
        self.assertEqual(similarity("abc", ""), 0.0)

    def test_token_f1(self):
        self.assertEqual(token_f1("a b c", "a b c"), 1.0)
        self.assertEqual(token_f1("a b c", "x y z"), 0.0)
        self.assertAlmostEqual(token_f1("a b", "a b c d"), 0.6667, places=3)

    def test_keyword_hits(self):
        result = keyword_hits("Refund within 30 days, unused item.", ["30 days", "refund", "packaging"])
        self.assertEqual(result["recall"], 0.6667)
        self.assertIn("packaging", result["missing"])
        self.assertEqual(result["found"], ["30 days", "refund"])

    def test_keyword_hits_arabic(self):
        result = keyword_hits("ترجع المنتج خلال 30 يوم من الاستلام", ["30 يوم", "الاستلام", "الضمان"])
        self.assertEqual(result["recall"], 0.6667)

    def test_token_estimate_and_cost(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("one two three four"), 6)
        self.assertGreater(estimate_cost("a " * 1000, "b " * 1000, 1.0, 2.0), 0.0)
        self.assertEqual(estimate_cost("", "", 1.0, 1.0), 0.0)

    def test_percentile(self):
        values = [10, 20, 30, 40, 50]
        self.assertEqual(percentile(values, 0.5), 30)
        self.assertEqual(percentile(values, 0.95), 50)
        self.assertEqual(percentile([], 0.5), 0.0)
        self.assertEqual(percentile([7], 0.95), 7.0)

    def test_criteria_pass_and_fail(self):
        case = EvalCase(id="a", prompt="q", expected="refund within 30 days", keywords=["refund"])
        passing = {"output": "refund within 30 days", "similarity": 1.0, "keyword_recall": 1.0, "exact_match": True, "latency_ms": 10}
        self.assertTrue(evaluate_criteria(case, passing)["passed"])
        failing = {"output": "no idea", "similarity": 0.1, "keyword_recall": 0.0, "exact_match": False, "latency_ms": 10}
        result = evaluate_criteria(case, failing)
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["checks"]), 2)
        self.assertTrue(all(not check["passed"] for check in result["checks"]))

    def test_criteria_must_include_and_latency(self):
        case = EvalCase(
            id="a",
            prompt="q",
            criteria={"must_include": ["Visa"], "max_latency_ms": 100},
        )
        result = evaluate_criteria(case, {"output": "we take cash", "latency_ms": 250})
        self.assertFalse(result["passed"])
        checks = {check["check"]: check["passed"] for check in result["checks"]}
        self.assertFalse(checks["must_include: Visa"])
        self.assertFalse(checks["latency_ms <= 100"])


if __name__ == "__main__":
    unittest.main()
