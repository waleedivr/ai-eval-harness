import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from evalharness.cli import main

CASES = Path(__file__).resolve().parents[1] / "cases" / "sample_cases.json"


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_validate(self):
        code, out, _ = run(["validate", "--cases", str(CASES)])
        self.assertEqual(code, 0)
        self.assertIn("10 cases", out)
        self.assertIn("arabic-refund", out)

    def test_validate_rejects_bad_file(self):
        bad = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        bad.write('{"cases": []}')
        bad.close()
        code, _, err = run(["validate", "--cases", bad.name])
        self.assertEqual(code, 2)
        self.assertIn("invalid", err)

    def test_run_writes_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp) / "report.md"
            js = Path(tmp) / "results.json"
            code, out, _ = run(
                [
                    "run",
                    "--cases",
                    str(CASES),
                    "--provider",
                    "mock:good",
                    "--provider",
                    "mock:degraded",
                    "--out",
                    str(md),
                    "--json-out",
                    str(js),
                    "--allow-failures",
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("ranking", out)
            self.assertTrue(md.is_file())
            payload = json.loads(js.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["results"]), 20)
            self.assertEqual(set(payload["summary"]), {"mock-good", "mock-degraded"})

    def test_run_exits_nonzero_on_failures(self):
        code, _, _ = run(["run", "--cases", str(CASES), "--provider", "mock:degraded"])
        self.assertEqual(code, 1)

    def test_run_prints_report_when_no_output_files(self):
        code, out, _ = run(["run", "--cases", str(CASES), "--provider", "mock:good"])
        self.assertEqual(code, 0)
        self.assertIn("# Evaluation report", out)

    def test_tag_filter(self):
        code, out, _ = run(["run", "--cases", str(CASES), "--provider", "mock:good", "--tag", "arabic"])
        self.assertEqual(code, 0)
        self.assertIn("cases: 2", out)

    def test_bad_provider_spec(self):
        code, _, err = run(["run", "--cases", str(CASES), "--provider", "nope:model"])
        self.assertEqual(code, 2)
        self.assertIn("unknown provider", err)

    def test_providers_listing(self):
        code, out, _ = run(["providers"])
        self.assertEqual(code, 0)
        self.assertIn("mock:good", out)
        self.assertIn("openai:", out)


if __name__ == "__main__":
    unittest.main()
