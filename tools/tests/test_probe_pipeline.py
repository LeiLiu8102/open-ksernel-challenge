"""Hermetic CPU tests: no SSH, CUDA import, GPU, or judge calls."""

import contextlib
import io
import json
import os
import signal
import time
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


H100 = Path(__file__).resolve().parents[1] / "h100"
sys.path.insert(0, str(H100))
from probe import InvalidProbe, Probe, paired_samples
from probe_events import PREFIX
from ready_queue import ReadyQueue


class FakeTimer:
    reps = 4
    overhead = 1

    def __init__(self):
        self.order = []
        self.values = {"candidate": iter([11, 15, 8, 13]), "control": iter([13, 22, 9, 12])}

    def _graph(self, fn):
        return fn

    def _replays(self, graph, reps):
        self.order.append(graph)
        return [next(self.values[graph])]


class ProbeTests(unittest.TestCase):
    def test_alternating_samples_and_paired_delta(self):
        timer = FakeTimer()
        result = paired_samples(timer, "candidate", "control")
        self.assertEqual(timer.order, ["candidate", "control", "control", "candidate"] * 2)
        self.assertEqual(result["candidate_samples_us"], [10, 14, 7, 12])
        self.assertEqual(result["delta_samples_us"], [-2, -7, -1, 1])
        self.assertEqual(result["delta_us"], -1.5)  # not the difference of unrelated medians (-0.5)
        self.assertTrue(result["ratio_valid"])

    def test_nonpositive_samples_do_not_create_fake_ratios(self):
        timer = FakeTimer()
        timer.overhead = 20
        result = paired_samples(timer, "candidate", "control")
        self.assertFalse(result["ratio_valid"])
        self.assertIsNone(result["speedup"])

    def test_diagnostic_resource_miss_does_not_block_timing(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(temp) / "result.json"
            with Probe("H01", __file__, output=output) as probe:
                probe.check("residency", True, observed=132)
                probe.check("shared_estimate", False, kind="diagnostic", observed=131200)
                result = probe.paired("smoke", "candidate", "control", reps=4, timer=FakeTimer())
                probe.conclude("promising", "independent paired diagnostic")
            saved = json.loads(output.read_text())
            self.assertEqual(saved["outcome"], "promising")
            self.assertEqual(saved["timings"]["smoke"], result)
            self.assertEqual(saved["checks"][1]["kind"], "diagnostic")

    def test_invalid_probe_records_reason_and_stops(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(temp) / "result.json"
            with self.assertRaises(InvalidProbe):
                with Probe("H01", __file__, output=output) as probe:
                    probe.check("byte_exact", False, reason="incorrect addressing")
            saved = json.loads(output.read_text())
            self.assertEqual(saved["outcome"], "invalid_probe")
            self.assertIn("incorrect addressing", saved["error"]["message"])

    def test_nonfinite_error_measurement_can_be_recorded(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(temp) / "result.json"
            with self.assertRaises(InvalidProbe):
                with Probe("H01", __file__, output=output) as probe:
                    probe.check("finite", False, observed=float("nan"), reason="non-finite output")
            self.assertEqual(json.loads(output.read_text())["checks"][0]["observed"], "nan")

    def test_caught_validity_failure_still_prevents_timing(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(temp) / "result.json"
            with Probe("H01", __file__, output=output) as probe:
                with self.assertRaises(InvalidProbe):
                    probe.check("safe_indexing", False)
                with self.assertRaises(InvalidProbe):
                    probe.paired("forbidden", "candidate", "control", reps=4, timer=FakeTimer())
            saved = json.loads(output.read_text())
            self.assertEqual(saved["outcome"], "invalid_probe")
            self.assertEqual(saved["timings"], {})

    def test_compiler_failure_is_execution_error_not_architecture_rejection(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(temp) / "result.json"
            with self.assertRaises(RuntimeError):
                with Probe("H01", __file__, output=output):
                    raise RuntimeError("NVRTC explicit void missing")
            self.assertEqual(json.loads(output.read_text())["outcome"], "execution_error")

    def test_promotion_requires_explicit_passing_checks(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            with Probe("H01", __file__, output=Path(temp) / "result.json") as probe:
                with self.assertRaises(ValueError):
                    probe.conclude("promotion_ready", "no full evaluation")
                probe.check("full_score", False, kind="promotion", observed=1.003)
                with self.assertRaises(ValueError):
                    probe.conclude("promotion_ready", "failed full evaluation")
                probe.conclude("diagnostic_complete", "small gain retained")

    def test_launch_uses_current_torch_capture_stream(self):
        kernel = mock.Mock()
        cp = mock.Mock()
        torch = mock.Mock()
        torch.cuda.current_stream.return_value.cuda_stream = 1234
        with mock.patch.dict(sys.modules, {"cupy": cp, "torch": torch}):
            Probe.launch(kernel, (8,), (128,), (1,), shared_mem=64)
        cp.cuda.ExternalStream.assert_called_once_with(1234)
        kernel.assert_called_once_with((8,), (128,), (1,), shared_mem=64, stream=cp.cuda.ExternalStream.return_value)

    def test_compile_forces_nvrtc_before_return(self):
        cp = mock.Mock()
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), mock.patch.dict(sys.modules, {"cupy": cp}):
            with Probe("H01", __file__, output=Path(temp) / "result.json") as probe:
                module = probe.compile("__global__ void kernel() {}", options=("-arch=sm_90a",))
            module.compile.assert_called_once_with()

    def test_resources_use_dynamic_smem_and_report_actual_capacity(self):
        cp, torch = mock.Mock(), mock.Mock()
        kernel = mock.Mock(ptr=123, num_regs=56, local_size_bytes=0, shared_size_bytes=128,
                           max_dynamic_shared_size_bytes=49152)
        cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor.return_value = 1
        torch.cuda.get_device_properties.return_value.multi_processor_count = 132
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), mock.patch.dict(sys.modules, {"cupy": cp, "torch": torch}):
            with Probe("H01", __file__, output=Path(temp) / "result.json") as probe:
                resource = probe.resources("kernel", kernel, threads=128, dynamic_shared=131072)
        self.assertEqual(kernel.max_dynamic_shared_size_bytes, 131072)
        cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor.assert_called_once_with(123, 128, 131072)
        self.assertEqual(resource["block_capacity"], 132)
        self.assertEqual(resource["static_shared_bytes"], 128)


class TelemetryTests(unittest.TestCase):
    def test_lock_phase_events_preserve_child_exit_and_real_lock(self):
        code = '''import os, sys
sys.path.insert(0, sys.argv[1])
import gpu_lock
gpu_lock.LOCK_PATH = sys.argv[2]
gpu_lock.OWNER_PATH = sys.argv[3]
import lock_run
sys.argv = ["lock_run.py", "unit", sys.executable, "-c", "print('child-output'); raise SystemExit(7)"]
raise SystemExit(lock_run.main())
'''
        with tempfile.TemporaryDirectory() as temp:
            env = os.environ.copy()
            env["OKC_RUN_ID"] = "unit-events"
            result = subprocess.run([sys.executable, "-c", code, str(H100), temp + "/lock", temp + "/owner"],
                                    env=env, capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 7, result.stderr)
        events = [json.loads(line[len(PREFIX):]) for line in result.stdout.splitlines() if line.startswith(PREFIX)]
        self.assertEqual([event["stage"] for event in events], ["waiting_gpu", "acquired", "released"])
        self.assertEqual(events[-1]["details"]["returncode"], 7)
        self.assertIn("child-output", result.stdout)

    def test_transport_events_without_network(self):
        output_root = H100.parents[1] / "h100_out"
        output_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="pipeline-events-", dir=output_root) as temp:
            root = Path(temp)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            (fake_bin / "ssh").write_text(
                "#!/bin/sh\nif [ \"$1\" = -G ]; then\n"
                "echo 'user unit'; echo 'hostname fake-events'; echo 'port 22'\nfi\nexit 0\n")
            (fake_bin / "rsync").write_text("#!/bin/sh\nexit 0\n")
            for path in fake_bin.iterdir():
                path.chmod(0o755)
            env = os.environ.copy()
            env.update(OKC_WS=root.name, OKC_H100="unit@fake-events", OKC_RUN_ID="unit-transport",
                       PATH=str(fake_bin) + os.pathsep + env.get("PATH", ""))
            result = subprocess.run(["/bin/sh", str(H100 / "run.sh"), "--lock", "true"], env=env,
                                    capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        stages = [json.loads(line[len(PREFIX):])["stage"] for line in result.stdout.splitlines() if line.startswith(PREFIX)]
        self.assertEqual(stages, ["syncing", "copying_back"])


FAKE_RUNNER = '''import json, os, subprocess, sys
event = {"run_id": os.environ["OKC_RUN_ID"], "stage": "acquired", "source": "test"}
print("OKC_EVENT " + json.dumps(event), flush=True)
command = sys.argv[2:]
command[0] = sys.executable
raise SystemExit(subprocess.call(command))
'''


class QueueTests(unittest.TestCase):
    def setUp(self):
        transport = mock.patch.dict(os.environ, {"OKC_H100": "unit@fake-admission"})
        transport.start()
        self.addCleanup(transport.stop)
        self.temp = tempfile.TemporaryDirectory(prefix="okc-queue-test-")
        self.root = Path(self.temp.name)
        self.problem = "muse_example"
        (self.root / self.problem / "dev").mkdir(parents=True)
        (self.root / "tools/h100").mkdir(parents=True)
        (self.root / "tools/h100/run.sh").write_text('exec python3 tools/h100/fake_runner.py "$@"\n')
        (self.root / "tools/h100/fake_runner.py").write_text(FAKE_RUNNER)
        (self.root / self.problem / "EXPERIMENTS.md").write_text(
            "## H01 — first\n- Result: pending.\n- Analysis: pending.\n## H02 — second\n- Result: pending.\n- Analysis: pending.\n")
        self.script = self.root / self.problem / "dev/probe.py"
        self.script.write_text("print('frozen-code', flush=True)\n")
        (self.root / ".gitignore").write_text("h100_out/\n")
        for args in (("init", "-q"), ("config", "user.email", "unit@test"),
                     ("config", "user.name", "Unit Test")):
            self.git(*args)
        self.commit()
        self.queue = ReadyQueue(self.root)

    def tearDown(self):
        self.queue.close()
        self.temp.cleanup()

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], stderr=subprocess.STDOUT)

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")

    def manifest(self, entry="H01", priority=0):
        return {"problem": self.problem, "experiment": entry, "workspace": "unit-" + entry.lower(),
                "owner": "unit", "question": "does this change the decision?", "independent": True,
                "priority": priority, "argv": ["python", self.problem + "/dev/probe.py"]}

    def test_admission_requires_explicit_host_before_snapshot_or_queue_mutation(self):
        for value in (None, "", "   "):
            with mock.patch.dict(os.environ, {}, clear=True):
                if value is not None:
                    os.environ["OKC_H100"] = value
                with self.assertRaisesRegex(ValueError, "set OKC_H100 explicitly"):
                    self.queue.add(self.manifest())
            self.assertEqual(self.queue.status(), [])
            self.assertFalse((self.root / "h100_out").exists())

    def test_admission_freezes_explicit_host_and_identity(self):
        with mock.patch.dict(os.environ, {"OKC_H100": "unit@new-vm", "OKC_H100_IDENTITY": "/tmp/unit-key"}):
            run_id = self.queue.add(self.manifest())
        row = self.queue.conn.execute("SELECT manifest FROM jobs WHERE id=?", (run_id,)).fetchone()
        self.assertEqual(json.loads(row["manifest"])["transport"],
                         {"OKC_H100": "unit@new-vm", "OKC_H100_IDENTITY": "/tmp/unit-key"})

    def test_ready_snapshot_ignores_subsequent_worktree_edits_and_exports_evidence(self):
        run_id = self.queue.add(self.manifest())
        self.script.write_text("raise RuntimeError('new WIP must never run')\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.queue.work(), 0)
        job = self.queue.status()[0]
        self.assertEqual(job["state"], "completed")
        target = self.queue.export(run_id)
        self.assertIn("frozen-code", (target / "stdout.log").read_text())
        events = [json.loads(line) for line in (target / "events.jsonl").read_text().splitlines()]
        self.assertIn("acquired", [event["stage"] for event in events])
        self.assertEqual(json.loads((target / "run.json").read_text())["revision"], self.git("rev-parse", "HEAD").decode().strip())
        with self.assertRaises(FileExistsError):
            self.queue.export(run_id)

    def test_priority_and_independent_failure_handoff(self):
        first = self.queue.add(self.manifest("H01", 1))
        second = self.queue.add(self.manifest("H02", 2))
        seen = []

        def executor(job):
            seen.append(job["id"])
            return 4 if job["id"] == second else 0

        self.assertEqual(self.queue.work(executor=executor), 1)
        self.assertEqual(seen, [second, first])
        self.assertEqual([j["state"] for j in self.queue.status()], ["completed", "failed"])

    def test_interruption_keeps_remote_state_unresolved_and_does_not_dispatch_next(self):
        first = self.queue.add(self.manifest("H01"))
        self.queue.add(self.manifest("H02"))
        with self.assertRaises(KeyboardInterrupt):
            self.queue.work(executor=mock.Mock(side_effect=KeyboardInterrupt))
        self.assertEqual([j["state"] for j in self.queue.status()], ["running", "ready"])
        with self.assertRaisesRegex(ValueError, "unresolved"):
            self.queue.work(executor=mock.Mock())
        self.queue.resolve(first, "operator confirmed remote lock free; no retry")
        self.assertEqual(self.queue.work(executor=lambda job: 0), 0)
        self.assertEqual([j["state"] for j in self.queue.status()], ["interrupted", "completed"])

    def test_ssh_disconnect_blocks_following_dispatch(self):
        self.queue.add(self.manifest("H01"))
        self.queue.add(self.manifest("H02"))
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            self.queue.work(executor=lambda job: 255)
        self.assertEqual([j["state"] for j in self.queue.status()], ["running", "ready"])

    def test_frozen_dependency_tamper_is_detected(self):
        run_id = self.queue.add(self.manifest())
        row = self.queue.conn.execute("SELECT source FROM jobs WHERE id=?", (run_id,)).fetchone()
        (Path(row["source"]) / "tools/h100/fake_runner.py").write_text("print('tampered')")
        with self.assertRaisesRegex(ValueError, "frozen source"):
            self.queue.work()

    def test_dirty_code_or_finalized_entry_cannot_be_ready(self):
        self.script.write_text("print('dirty')\n")
        with self.assertRaisesRegex(ValueError, "commit"):
            self.queue.add(self.manifest())
        self.commit()
        (self.root / self.problem / "EXPERIMENTS.md").write_text("## H01 — old\n- Result: failed.\n")
        self.commit()
        with self.assertRaisesRegex(ValueError, "pending"):
            self.queue.add(self.manifest())

    def test_python3_manifest_runs_without_a_preregistration_repair(self):
        manifest = self.manifest()
        manifest["argv"][0] = "python3"
        run_id = self.queue.add(manifest)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.queue.work(), 0)
        row = self.queue.conn.execute("SELECT manifest, state FROM jobs WHERE id=?", (run_id,)).fetchone()
        self.assertEqual(row["state"], "completed")
        self.assertEqual(json.loads(row["manifest"])["argv"][0], "python3")

    def test_duplicate_workspace_entry_or_dependent_command_is_rejected(self):
        first = self.queue.add(self.manifest())
        with self.assertRaises(ValueError):
            self.queue.add(self.manifest())
        bad = self.manifest("H02")
        bad["independent"] = False
        with self.assertRaisesRegex(ValueError, "independent"):
            self.queue.add(bad)
        bad = self.manifest("H02")
        bad["argv"] = ["sh", "-c", "okc submit"]
        with self.assertRaisesRegex(ValueError, "no shell"):
            self.queue.add(bad)
        self.queue.cancel(first, "user paused")
        self.assertEqual(self.queue.status()[0]["state"], "cancelled")

    def test_one_worker_and_no_implicit_retry(self):
        self.assertFalse(self.queue.summary()["worker_active"])
        with self.queue.worker_lock():
            self.assertTrue(self.queue.summary()["worker_active"])
            with self.assertRaisesRegex(ValueError, "already active"):
                with self.queue.worker_lock():
                    self.fail("second worker acquired lock")

    def test_owner_wait_does_not_cancel_or_infer_a_success(self):
        run_id = self.queue.add(self.manifest())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.queue.wait(run_id, timeout=.001), 3)
            self.assertEqual(self.queue.status()[0]["state"], "ready")
            self.queue.work(executor=lambda job: 5)
            self.assertEqual(self.queue.wait(run_id), 0)
        self.assertEqual(self.queue.status()[0]["returncode"], 5)
        with self.assertRaises(ValueError):
            self.queue.wait("unknown")

    def test_owner_finish_scopes_commit_and_is_idempotent(self):
        run_id = self.queue.add(self.manifest())
        self.queue.work(executor=lambda job: 0)
        self.script.write_text("print('next WIP must not be committed')\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.queue.finish(run_id, analysis="Measured floor is 4 us; implement the core next.", decision="next")
            head = self.git("rev-parse", "HEAD")
            self.queue.finish(run_id, analysis="Measured floor is 4 us; implement the core next.", decision="next")
        self.assertEqual(self.git("rev-parse", "HEAD"), head)
        self.assertIn(b"frozen-code", self.git("show", "HEAD:" + self.problem + "/dev/probe.py"))
        self.assertIn("- Analysis: Measured floor is 4 us", (self.root / self.problem / "EXPERIMENTS.md").read_text())
        self.assertTrue(self.queue.status()[0]["analysis_complete"])
        self.assertTrue(self.queue.status()[0]["observed_phase_seconds"])
        self.assertFalse((Path(self.queue.conn.execute("SELECT source FROM jobs").fetchone()[0]).parent / "source.tar").exists())

    def test_owner_finish_recovers_failed_commit_without_repeating_analysis(self):
        run_id = self.queue.add(self.manifest())
        self.queue.work(executor=lambda job: 0)
        real_run = subprocess.run
        def fail_commit(command, **kwargs):
            if "commit" in command:
                raise subprocess.CalledProcessError(1, command)
            return real_run(command, **kwargs)
        with mock.patch("ready_queue.subprocess.run", side_effect=fail_commit):
            with self.assertRaises(subprocess.CalledProcessError):
                self.queue.finish(run_id, analysis="Failed floor: close.", decision="close")
        self.assertFalse(self.queue.status()[0]["analysis_complete"])
        with self.assertRaisesRegex(ValueError, "same analysis"):
            self.queue.finish(run_id, analysis="Changed conclusion", decision="close")
        self.queue.finish(run_id, analysis="Failed floor: close.", decision="close")
        self.assertTrue(self.queue.status()[0]["analysis_complete"])

    def test_diagnostic_exit_zero_is_insufficient_for_promotion(self):
        run_id = self.queue.add(self.manifest())
        self.queue.work(executor=lambda job: 0)
        with self.assertRaisesRegex(ValueError, "full-candidate"):
            self.queue.finish(run_id, analysis="No production score.", decision="promote")

    def test_benchmark_json_is_exported_and_nonfinite_fact_can_be_finalized(self):
        manifest = self.manifest()
        (self.root / "tools/h100/bench.py").write_text("print('fixture')\n")
        self.commit()
        manifest["argv"] = ["python", "tools/h100/bench.py", self.problem, "--tests", "--scored", "--json", "h100_out/benchmark.json"]
        run_id = self.queue.add(manifest)
        row = self.queue.conn.execute("SELECT source FROM jobs WHERE id=?", (run_id,)).fetchone()
        result = Path(row["source"]) / "h100_out" / manifest["workspace"] / "benchmark.json"
        result.parent.mkdir(parents=True)
        result.write_text(json.dumps({"geomean_speedup": float('nan'), "checks_passed": False}))
        self.queue.work(executor=lambda job: 1)
        with self.assertRaisesRegex(ValueError, "full-candidate"):
            self.queue.finish(run_id, analysis="Nonfinite score cannot promote.", decision="promote")
        self.queue.finish(run_id, analysis="Invalid timing; retry with a new entry.", decision="retry")
        exported = self.root / self.problem / "dev/results/H01/benchmark.json"
        self.assertTrue(exported.is_file())
        self.assertTrue(self.queue.status()[0]["analysis_complete"])

    def test_export_publish_is_atomic_and_interruption_is_resumable(self):
        run_id = self.queue.add(self.manifest())
        self.queue.work(executor=lambda job: 0)
        real_write = Path.write_text
        def interrupted(path, *args, **kwargs):
            if path.name == "events.jsonl":
                raise OSError("interrupted export")
            return real_write(path, *args, **kwargs)
        with mock.patch.object(Path, "write_text", interrupted):
            with self.assertRaisesRegex(OSError, "interrupted export"):
                self.queue.export(run_id)
        destination = self.root / self.problem / "dev/results/H01"
        self.assertFalse(destination.exists())
        result = self.queue.export(run_id, reuse=True)
        self.assertTrue((result / "run.json").is_file())
        self.assertTrue((result / "events.jsonl").is_file())
        self.assertFalse(result.with_name(".exporting-" + run_id).exists())

    def test_sigkill_worker_preserves_unresolved_job_and_live_child_lock(self):
        import fcntl
        first = self.queue.add(self.manifest("H01"))
        second = self.queue.add(self.manifest("H02"))
        code = r"""import fcntl, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from ready_queue import ReadyQueue
root = Path(sys.argv[2])
def executor(job):
    child_code = '''import fcntl, sys, time
from pathlib import Path
root = Path(sys.argv[1])
with (root / 'remote.lock').open('a+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    (root / 'remote-started').touch()
    while not (root / 'remote-release').exists():
        time.sleep(.01)
'''
    child = subprocess.Popen([sys.executable, '-c', child_code, str(root)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    (root / 'remote-pid').write_text(str(child.pid))
    while True:
        time.sleep(.01)
ReadyQueue(root).work(executor=executor)
"""
        worker = subprocess.Popen([sys.executable, "-c", code, str(H100), str(self.root)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        remote_pid = None
        try:
            deadline = time.monotonic() + 5
            while not (self.root / "remote-started").exists():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
            remote_pid = int((self.root / "remote-pid").read_text())
            worker.kill(); worker.wait(timeout=5)
            self.assertEqual(worker.returncode, -signal.SIGKILL)
            with (self.root / "remote.lock").open("a+") as lock:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute = mock.Mock(return_value=0)
            with self.assertRaisesRegex(ValueError, "unresolved"):
                self.queue.work(executor=execute)
            execute.assert_not_called()
            (self.root / "remote-release").touch()
            deadline = time.monotonic() + 5
            while True:
                with (self.root / "remote.lock").open("a+") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(.01)
            self.queue.resolve(first, "CPU mock child released its lock; no automatic retry")
            self.assertEqual(self.queue.work(executor=execute), 0)
            self.assertEqual(execute.call_args.args[0]["id"], second)
            self.assertEqual([j["state"] for j in self.queue.status()], ["interrupted", "completed"])
        finally:
            if worker.poll() is None:
                worker.kill(); worker.wait(timeout=5)
            if remote_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(remote_pid, signal.SIGTERM)

    def test_sigkill_after_git_commit_retries_without_duplicate_commit(self):
        run_id = self.queue.add(self.manifest())
        self.queue.work(executor=lambda job: 0)
        hook = self.root / ".git/hooks/post-commit"
        hook.write_text("#!/bin/sh\nif [ -n \"$OKC_TEST_FINISH_PID\" ]; then kill -KILL \"$OKC_TEST_FINISH_PID\"; fi\n")
        hook.chmod(0o755)
        code = """import os, sys
sys.path.insert(0, sys.argv[1])
from ready_queue import ReadyQueue
os.environ['OKC_TEST_FINISH_PID'] = str(os.getpid())
ReadyQueue(sys.argv[2]).finish(sys.argv[3], analysis='Synthetic child committed before crash.', decision='next')
"""
        result = subprocess.run([sys.executable, "-c", code, str(H100), str(self.root), run_id],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, -signal.SIGKILL, result.stderr)
        self.assertFalse(self.queue.status()[0]["analysis_complete"])
        before = self.git("rev-parse", "HEAD")
        self.queue.finish(run_id, analysis="Synthetic child committed before crash.", decision="next")
        self.assertEqual(self.git("rev-parse", "HEAD"), before)
        self.assertTrue(self.queue.status()[0]["analysis_complete"])

    def test_live_concurrent_git_commit_preserves_intent_and_other_paths(self):
        run_id = self.queue.add(self.manifest())
        self.queue.work(executor=lambda job: 0)
        other = self.root / "muse_other/side.txt"
        other.parent.mkdir()
        other.write_text("another owner's work\n")
        self.git("add", "--", "muse_other/side.txt")
        hook = self.root / ".git/hooks/pre-commit"
        hook.write_text("#!/bin/sh\nif [ \"$OKC_TEST_HOLD_COMMIT\" = 1 ]; then touch .git/writer-entered; while [ ! -f .git/writer-release ]; do sleep .01; done; fi\n")
        hook.chmod(0o755)
        env = dict(os.environ, OKC_TEST_HOLD_COMMIT="1")
        writer = subprocess.Popen(["git", "-C", str(self.root), "commit", "-qm", "other owner", "--", "muse_other/side.txt"], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 5
            while not (self.root / ".git/writer-entered").exists():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
            self.assertTrue((self.root / ".git/index.lock").exists())
            with self.assertRaises(subprocess.CalledProcessError):
                self.queue.finish(run_id, analysis="Synthetic valid floor; next core.", decision="next")
            self.assertFalse(self.queue.status()[0]["analysis_complete"])
            self.assertTrue((self.root / ".git/index.lock").exists())
            (self.root / ".git/writer-release").touch()
            writer.communicate(timeout=5)
            self.assertEqual(writer.returncode, 0)
            self.queue.finish(run_id, analysis="Synthetic valid floor; next core.", decision="next")
            paths = self.git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").decode().splitlines()
            self.assertTrue(all(p.startswith(self.problem + "/") for p in paths))
            self.assertEqual(other.read_text(), "another owner's work\n")
            self.assertTrue(self.queue.status()[0]["analysis_complete"])
        finally:
            (self.root / ".git/writer-release").touch()
            if writer.poll() is None:
                writer.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
