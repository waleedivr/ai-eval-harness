import json
import unittest

from evalharness.cases import EvalCase
from evalharness.providers import MockProvider
from evalharness.report import markdown_report, to_json
from evalharness.runner import run_suite


class ReportTests(unittest.TestCase):
    def setUp(self):
        cases = [
            EvalCase(id="a", prompt="refund?", expected="30 days refund", keywords=["30 days"]),
            EvalCase(id="b", prompt="ship?", expected="75 EGP shipping", keywords=["75 EGP"]),
        ]
        self.run = run_suite([MockProvider("good"), MockProvider("degraded")], cases, suite_name="demo-suite")

    def test_markdown_has_the_sections(self):
        report = markdown_report(self.run)
        self.assertIn("# Evaluation report: demo-suite", report)
        self.assertIn("## Summary", report)
        self.assertIn("## Per-case results", report)
        self.assertIn("## Failures", report)
        self.assertIn("mock-good", report)
        self.assertIn("mock-degraded", report)

    def test_markdown_is_valid_pipe_table_shape(self):
        report = markdown_report(self.run)
        header = next(line for line in report.splitlines() if line.startswith("| Provider"))
        self.assertEqual(header.count("|"), 11)
        for line in report.splitlines():
            if line.startswith("| mock-"):
                self.assertEqual(line.count("|"), 11)

    def test_failures_are_listed_with_reasons(self):
        report = markdown_report(self.run)
        self.assertIn("Failed check", report)

    def test_json_round_trip(self):
        payload = json.loads(to_json(self.run))
        self.assertEqual(payload["suite"], "demo-suite")
        self.assertEqual(len(payload["results"]), 4)
        self.assertIn("summary", payload)

    def test_no_failures_message(self):
        run = run_suite([MockProvider("good")], [EvalCase(id="a", prompt="q", expected="e")], suite_name="clean")
        self.assertIn("None.", markdown_report(run))


if __name__ == "__main__":
    unittest.main()
