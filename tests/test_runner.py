import unittest

from evalharness.cases import EvalCase
from evalharness.providers import CallableProvider, MockProvider, ProviderError
from evalharness.runner import ranking, run_case, run_suite, summarize


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.cases = [
            EvalCase(id="a", prompt="refund?", expected="30 days refund", keywords=["30 days"]),
            EvalCase(id="b", prompt="ship?", expected="75 EGP shipping", keywords=["75 EGP"]),
        ]

    def test_run_case_scores_a_perfect_answer(self):
        result = run_case(MockProvider("good"), self.cases[0])
        self.assertTrue(result["passed"])
        self.assertEqual(result["metrics"]["similarity"], 1.0)
        self.assertEqual(result["metrics"]["keyword_recall"], 1.0)
        self.assertIsNone(result["error"])

    def test_run_case_scores_a_bad_answer(self):
        provider = CallableProvider(lambda prompt: "no idea", name="dumb")
        result = run_case(provider, self.cases[0])
        self.assertFalse(result["passed"])
        self.assertLess(result["metrics"]["similarity"], 0.5)
        self.assertIn("30 days", result["metrics"]["keyword_missing"])

    def test_provider_failure_is_captured_not_raised(self):
        def broken(prompt):
            raise ProviderError("api down")

        result = run_case(CallableProvider(broken, name="broken"), self.cases[0])
        self.assertFalse(result["passed"])
        self.assertIn("api down", result["error"])

    def test_summarize(self):
        results = [run_case(MockProvider("good"), case) for case in self.cases]
        stats = summarize(results)
        self.assertEqual(stats["cases"], 2)
        self.assertEqual(stats["passed"], 2)
        self.assertEqual(stats["pass_rate"], 1.0)
        self.assertEqual(stats["errors"], 0)

    def test_run_suite_structure_and_ranking(self):
        run = run_suite([MockProvider("degraded"), MockProvider("good")], self.cases, suite_name="demo")
        self.assertEqual(run["suite"], "demo")
        self.assertEqual(len(run["results"]), 4)
        self.assertEqual(set(run["summary"]), {"mock-degraded", "mock-good"})
        order = [row["provider"] for row in ranking(run)]
        self.assertEqual(order[0], "mock-good")
        self.assertEqual([row["rank"] for row in ranking(run)], [1, 2])

    def test_progress_callback_receives_lines(self):
        lines = []
        run_suite([MockProvider("good")], self.cases[:1], progress=lines.append)
        self.assertEqual(len(lines), 1)
        self.assertIn("mock-good", lines[0])

    def test_cost_is_estimated_from_prices(self):
        provider = MockProvider("good")
        provider.price_in_per_1k = 1.0
        provider.price_out_per_1k = 2.0
        result = run_case(provider, self.cases[0])
        self.assertGreater(result["metrics"]["cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
