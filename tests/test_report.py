import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_bench.report import write_report


def result(task, condition, solved, *, seed=42, attempts=1, lesson_ids=()):
    return {
        "seed": seed,
        "task_id": task,
        "family": "boundaries",
        "condition": condition,
        "solved": solved,
        "attempts": attempts,
        "prompt_tokens": 100 * attempts,
        "completion_tokens": 50 * attempts,
        "seconds": attempts / 2,
        "lesson_ids": list(lesson_ids),
    }


class ReportTests(unittest.TestCase):
    def report(self, results, attempts=(), **overrides):
        metadata = {
            "status": "complete",
            "model": "test model",
            "runtime": "test runtime",
            "seeds": [42],
            **overrides,
        }
        with TemporaryDirectory() as folder:
            out = Path(folder)
            write_report(out, metadata, results, list(attempts))
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            markdown = (out / "report.md").read_text(encoding="utf-8")
        return summary, markdown

    def test_paired_metrics_and_retrieval(self):
        results = [
            result("helpful", "single", False),
            result("helpful", "retry", False, attempts=3),
            result("helpful", "memory", True, attempts=2, lesson_ids=("L1",)),
            result("unchanged", "single", True),
            result("unchanged", "retry", True),
            result("unchanged", "memory", True),
            result("worse", "single", False, seed=123),
            result("worse", "retry", True, seed=123, attempts=2),
            result("worse", "memory", False, seed=123, attempts=3, lesson_ids=("L1", "L1")),
        ]
        attempts = [
            {
                "task_id": "worse",
                "seed": 123,
                "condition": "shared",
                "attempt": 1,
                "public_pass": False,
                "failure_tag": "empty",
            },
            {
                "task_id": "worse",
                "seed": 123,
                "condition": "memory",
                "attempt": 2,
                "public_pass": False,
                "failure_tag": "empty",
                "lesson_id": "L1",
            },
        ]
        lesson = {
            "id": "L1",
            "task_id": "dev_boundaries",
            "family": "boundaries",
            "failure_tag": "off_by_one",
            "lesson": "Exclude the stop index in half-open ranges.",
            "seed": 17,
            "attempt": 2,
        }
        summary, markdown = self.report(results, attempts, memory_entries=[lesson], seeds=[42, 123])
        totals = summary["overall"]
        self.assertEqual(totals["retry"]["pass_rate"], 2 / 3)
        self.assertEqual(totals["memory"]["delta_pp_vs_retry"], 0)
        self.assertEqual(totals["memory"]["mean_attempts_per_solved"], 1.5)
        self.assertEqual(totals["retry"]["prompt_tokens"], 600)
        self.assertEqual(totals["memory"]["completion_tokens"], 300)
        self.assertEqual(totals["memory"]["seconds"], 3)
        self.assertEqual(summary["by_seed"]["42"]["memory"]["delta_pp_vs_retry"], 50)
        self.assertEqual(summary["by_seed"]["123"]["memory"]["delta_pp_vs_retry"], -100)
        self.assertEqual(summary["paired_outcomes"], {"helped": 1, "unchanged": 1, "worse": 1})
        self.assertEqual(summary["paired_outcomes_with_retrieval"], {"helped": 1, "unchanged": 0, "worse": 1})
        case = next(case for case in summary["cases"] if case["task_id"] == "worse")
        self.assertEqual(case["lesson_ids"], ["L1"])
        self.assertEqual(case["tag_mismatches"][0]["preceding_failure_tag"], "empty")
        self.assertIn(lesson["lesson"], markdown)
        self.assertIn("0 in API fees", markdown)

    def test_excludes_partial_pairs_and_preserves_zero_pass_rate(self):
        rows = [
            result("complete", "single", False),
            result("complete", "retry", False, attempts=3),
            result("complete", "memory", False, attempts=3),
            result("partial", "retry", True, seed=123),
        ]
        summary, markdown = self.report(rows, status="incomplete", seeds=[42, 123])
        self.assertEqual(summary["partial_task_seed_pairs_excluded"], 1)
        self.assertEqual(summary["overall"]["retry"]["tasks"], 1)
        self.assertEqual(summary["overall"]["retry"]["pass_rate"], 0)
        self.assertIsNone(summary["overall"]["retry"]["mean_attempts_per_solved"])
        self.assertIsNone(summary["by_seed"]["123"]["retry"]["pass_rate"])
        self.assertIn("No held-out pair received", markdown)

    def test_reports_empty_run_and_setup_costs(self):
        summary, markdown = self.report(
            [],
            status="incomplete",
            wall_seconds=12,
            development_prompt_tokens=1500,
            development_completion_tokens=250,
        )
        self.assertEqual(summary["task_seed_pairs"], 0)
        self.assertEqual(summary["paired_outcomes"], {"helped": 0, "unchanged": 0, "worse": 0})
        self.assertIn("12.0 seconds", markdown)
        self.assertIn("1,500 prompt and 250 completion tokens", markdown)


if __name__ == "__main__":
    unittest.main()
