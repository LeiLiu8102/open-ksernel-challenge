"""CPU-only report tests for the single H100 mini-judge implementation."""

import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock


BENCH_PATH = Path(__file__).resolve().parents[1] / "h100" / "bench.py"


def load_bench():
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None))
    lock = types.SimpleNamespace(gpu_lock=lambda label: contextlib.nullcontext())
    spec = importlib.util.spec_from_file_location("_test_bench_report", BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"torch": torch, "gpu_lock": lock}):
        spec.loader.exec_module(module)
    return module, lock


class BenchReportTests(unittest.TestCase):
    def setUp(self):
        self.bench, self.lock = load_bench()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.problem = self.root / "muse_bf16_proj"
        self.problem.mkdir()
        self.candidate = self.problem / "submission.py"
        self.candidate.write_text("# candidate identity\n")
        (self.problem / "TASK.md").write_text(
            "pass these 1 tests\n```\nx 1\n```\n\n"
            "| load | shape | weight | floor |\n|---|---|---|---|\n"
            "| decode | x 2 | 2 | 1 |\n| decode | x 3 | 3 | 1 |\n"
            "| verify | x 4 | 1 | 1 |\n")
        self.output = self.root / "h100_out" / "benchmark.json"
        self.reference = types.SimpleNamespace(
            generate_input=lambda **kwargs: kwargs,
            check_implementation=lambda data, output, weights: (True, "correct"),
        )
        self.submission = types.SimpleNamespace(kernel_fn=lambda data: data)
        self.baseline = types.SimpleNamespace(kernel_fn=lambda data: data)

    def invoke(self, *args, timing=None):
        def load(path, name):
            return {"reference": self.reference, "submission": self.submission, "baseline": self.baseline}[name]

        timer = mock.Mock()
        timer.paired.side_effect = timing or [(2., 6., 3.), (4., 8., 2.), (5., 20., 4.)]
        with mock.patch.object(self.bench, "_load", side_effect=load), \
                mock.patch.object(self.bench, "Timer", return_value=timer), \
                mock.patch.dict(sys.modules, {"gpu_lock": self.lock}), \
                mock.patch.object(sys, "path", sys.path.copy()), \
                mock.patch("os.getcwd", return_value=str(self.root)), \
                contextlib.redirect_stdout(io.StringIO()) as stdout, \
                contextlib.redirect_stderr(io.StringIO()):
            result = self.bench.main([str(self.problem), *args])
        return result, stdout.getvalue(), timer

    def report(self):
        return json.loads(self.output.read_text())

    def test_full_report_preserves_weighted_load_math_and_case_kinds(self):
        result, stdout, timer = self.invoke("--tests", "--scored", "--json", str(self.output))
        report = self.report()
        self.assertEqual(result, 0)
        self.assertTrue(report["complete"])
        self.assertTrue(report["checks_passed"])
        self.assertEqual(report["candidate_sha256"], hashlib.sha256(self.candidate.read_bytes()).hexdigest())
        self.assertEqual(report["routing"], "public-cases")
        self.assertTrue(report["args"]["tests"])
        self.assertEqual([r["kind"] for r in report["records"]], ["test", "scored", "scored", "scored"])
        self.assertEqual([r["seed"] for r in report["records"]], list(range(20261023, 20261027)))
        self.assertEqual(report["loads"]["decode"]["ours_us"], 2 * 2 + 3 * 4)
        self.assertEqual(report["loads"]["decode"]["baseline_us"], 2 * 6 + 3 * 8)
        self.assertAlmostEqual(report["geomean_speedup"], math.sqrt((36 / 16) * 4))
        self.assertEqual(timer.paired.call_count, 3)
        self.assertIn("geometric mean", stdout)

    def test_failed_case_never_produces_partial_geomean(self):
        self.reference.check_implementation = lambda data, output, weights: (data["x"] != 3, "checked")
        result, stdout, _ = self.invoke("--scored", "--json", str(self.output))
        report = self.report()
        self.assertEqual(result, 1)
        self.assertTrue(report["complete"])
        self.assertFalse(report["checks_passed"])
        self.assertNotIn("geomean_speedup", report)
        self.assertNotIn("geometric mean", stdout)
        self.assertEqual([r["passed"] for r in report["records"]], [True, False, True])

    def test_exception_keeps_prior_records_and_error_without_score(self):
        def generate(**kwargs):
            if kwargs["x"] == 3:
                raise RuntimeError("intentional fixture failure")
            return kwargs

        self.reference.generate_input = generate
        result, _, _ = self.invoke("--scored", "--json", str(self.output))
        report = self.report()
        self.assertEqual(result, 1)
        self.assertFalse(report["complete"])
        self.assertFalse(report["checks_passed"])
        self.assertIn("RuntimeError: intentional", report["error"])
        self.assertEqual(len(report["records"]), 2)
        self.assertEqual(report["records"][0]["ours_us"], 2.)
        self.assertNotIn("geomean_speedup", report)

    def test_empty_selection_empty_case_and_zero_repetitions_fail(self):
        for arguments in ((), ("--case", ""), ("--tests", "--reps", "0")):
            with self.subTest(arguments=arguments):
                result, _, timer = self.invoke(*arguments, "--json", str(self.output))
                report = self.report()
                self.assertEqual(result, 1)
                self.assertFalse(report["complete"])
                self.assertFalse(report["checks_passed"])
                self.assertIn("error", report)
                timer.paired.assert_not_called()

    def test_requested_empty_task_sections_fail_even_with_explicit_case(self):
        (self.problem / "TASK.md").write_text("# No cases\n")
        for flag in ("--tests", "--scored"):
            with self.subTest(flag=flag):
                result, _, _ = self.invoke(flag, "--case", "x=1", "--json", str(self.output))
                self.assertEqual(result, 1)
                self.assertIn("empty", self.report()["error"])

    def test_nonpositive_or_nonfinite_times_fail_without_serializing_nan(self):
        for bad in (0., -1., math.nan, math.inf):
            for side in (0, 1, 2):
                timing = [2., 6., 3.]
                timing[side] = bad
                with self.subTest(bad=bad, side=side):
                    result, _, _ = self.invoke("--scored", "--json", str(self.output), timing=[tuple(timing)])
                    self.assertEqual(result, 1)
                    report = self.report()
                    self.assertFalse(report["complete"])
                    self.assertNotIn("geomean_speedup", report)
                    self.assertIn("non-positive/non-finite", report["error"])

    def test_no_time_checks_are_complete_but_have_no_score(self):
        result, _, timer = self.invoke("--scored", "--no-time", "--json", str(self.output))
        report = self.report()
        self.assertEqual(result, 0)
        self.assertTrue(report["complete"])
        self.assertTrue(report["checks_passed"])
        self.assertNotIn("geomean_speedup", report)
        self.assertEqual(report["loads"], {})
        timer.paired.assert_not_called()

    def test_legacy_without_json_does_not_create_artifact(self):
        result, stdout, _ = self.invoke("--case", "x=1")
        self.assertEqual(result, 0)
        self.assertIn("all checks passed", stdout)
        self.assertFalse(self.output.exists())

    def test_layer_reports_explicit_partial_routing_label(self):
        replacement = self.root / "muse_decode_layer"
        self.problem.rename(replacement)
        self.problem = replacement
        result, _, _ = self.invoke("--tests", "--json", str(self.output))
        self.assertEqual(result, 0)
        self.assertEqual(self.report()["routing"], "partial-public-proxy")

    def test_json_cannot_escape_output_directory(self):
        for output in (self.root / "outside.json", self.root / "h100_out"):
            with self.subTest(output=output), self.assertRaises(SystemExit) as raised:
                self.invoke("--tests", "--json", str(output))
            self.assertEqual(raised.exception.code, 2)
        with tempfile.TemporaryDirectory() as outside:
            (self.root / "h100_out").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(SystemExit):
                self.invoke("--tests", "--json", str(self.output))

    def test_timer_rejects_bad_raw_samples_before_ratio_clamping(self):
        # Exercise real paired() with a fake event stream; torch is never used.
        timer = object.__new__(self.bench.Timer)
        timer.reps = 1
        timer.overhead = 3.
        timer._graph = lambda fn: fn
        for raw in (2., 3., math.inf, math.nan):
            timer._replays = mock.Mock(side_effect=[[raw], [6.]])
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "overhead-adjusted"):
                timer.paired(lambda: None, lambda: None)


if __name__ == "__main__":
    unittest.main()
