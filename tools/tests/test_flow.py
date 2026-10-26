"""Hermetic experiment lifecycle tests: fake transport, real temporary Git."""
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

FILE = Path(__file__).resolve().parents[1] / 'flow.py'
spec = importlib.util.spec_from_file_location('flow', FILE)
flow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flow)
P = 'muse_bf16_proj'
Q = 'muse_attention_decode'


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        for problem in (P, Q):
            d = self.root / problem
            (d / 'dev').mkdir(parents=True)
            (d / 'TASK.md').write_text('task')
            (d / 'EXPERIMENTS.md').write_text('# Experiments\n\n## H01 — old\n\n- Result: done.\n')
            (d / 'dev/probe.py').write_text('print("original")\n')
        (self.root / '.gitignore').write_text('.scratch/\nh100_out/\n')
        h100 = self.root / 'tools/h100'
        h100.mkdir(parents=True)
        # Emulates run.sh copy-back without starting SSH, CUDA, or external services.
        (h100 / 'run.sh').write_text('''#!/bin/sh
python3 - "$@" <<'CODE'
import json, os
from pathlib import Path
import sys
args = sys.argv[1:]
run_id = args[3]
command = args[5:]
folder = Path('h100_out') / os.environ['OKC_WS']
receipt = folder / 'workflow' / run_id / 'execution.json'
receipt.parent.mkdir(parents=True)
receipt.write_text(json.dumps(dict(run_id=run_id, command=command, released_at=2, locked_seconds=0.1)))
(folder / 'benchmark.json').write_text(json.dumps(dict(complete=True, checks_passed=True, geomean_speedup=1.1)))
print('fake-run')
CODE
''')
        subprocess.run(['git', 'init', '-q', str(self.root)], check=True)
        for key, value in [('user.name', 'Test'), ('user.email', 'test@example.invalid')]:
            subprocess.run(['git', '-C', str(self.root), 'config', key, value], check=True)
        subprocess.run(['git', '-C', str(self.root), 'add', '.'], check=True)
        subprocess.run(['git', '-C', str(self.root), 'commit', '-qm', 'initial'], check=True)

    def plan(self, problem=P, entry='H02'):
        return dict(problem=problem, entry=entry, owner=problem, workspace=f'{problem}-{entry}',
                    hypothesis='Traffic reduction fits the budget', decision_question='Measure the transfer floor',
                    gate='Checks pass and <= 10 us', independent=True, stage='A',
                    budget=dict(complete_ceiling_us=15, stage_ceiling_us=10, derivation='Measured incumbent minus serialized epilogue'),
                    inputs=[f'{problem}/dev/probe.py'], command=['python', f'{problem}/dev/probe.py'],
                    checks=[dict(path='complete', op='eq', value=True), dict(path='checks_passed', op='eq', value=True)])

    def prepare(self, **kwargs):
        return flow.prepare(self.root, self.plan(**kwargs))

    def test_end_to_end_and_path_limited_commit(self):
        path = self.prepare()
        # Unrelated owner can modify a different problem while this job runs/commits.
        other = self.root / Q / 'dev/probe.py'
        other.write_text('print("unrelated work")\n')
        flow.dispatch(self.root)
        item = flow.read(path)
        self.assertEqual(item['state'], 'needs_analysis')
        self.assertEqual(item['gate_result']['status'], 'pass')
        self.assertTrue((path.parent / 'stdout.log').is_file())
        self.assertTrue((self.root / 'h100_out' / item['workspace'] / 'benchmark.json').is_file())
        self.assertEqual(item['overlays'], [])  # unchanged sources are referenced by Git, never recopied
        flow.finish(self.root, P, 'H02', 'The structural floor passes; measure the real core next.', 'next')
        self.assertEqual(flow.read(path)['state'], 'done')
        self.assertIn('structural floor passes', (self.root / P / 'EXPERIMENTS.md').read_text())
        self.assertEqual(flow.git(self.root, 'diff', '--name-only').decode().strip(), f'{Q}/dev/probe.py')
        self.assertNotIn('pending.', (self.root / P / 'EXPERIMENTS.md').read_text())
        self.assertFalse((self.root / '.scratch/workflow').joinpath('source.tar').exists())

    def test_overlay_is_frozen_and_later_mutation_cannot_be_committed(self):
        source = self.root / P / 'dev/probe.py'
        source.write_text('print("candidate")\n')
        path = self.prepare()
        source.write_text('print("new unrelated candidate")\n')
        target = self.root / '.scratch/frozen'
        target.mkdir(parents=True)
        flow.freeze(self.root, flow.read(path), target, path.parent)
        self.assertEqual((target / P / 'dev/probe.py').read_text(), 'print("candidate")\n')
        item = flow.read(path); item['state'] = 'needs_analysis'; flow.save(path, item)
        with self.assertRaisesRegex(ValueError, 'input changed'):
            flow.finish(self.root, P, 'H02', 'analysis', 'close')

    def test_tampered_overlay_rejected(self):
        (self.root / P / 'dev/probe.py').write_text('candidate')
        path = self.prepare()
        (path.parent / 'inputs' / P / 'dev/probe.py').write_text('tampered')
        target = self.root / '.scratch/frozen'; target.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'frozen input changed'):
            flow.freeze(self.root, flow.read(path), target, path.parent)

    def test_other_owner_untracked_source_does_not_block(self):
        (self.root / Q / 'dev/next.py').write_text('new helper')
        self.prepare()

    def test_own_omitted_helper_rejected(self):
        (self.root / P / 'dev/helper.py').write_text('changed helper')
        with self.assertRaisesRegex(ValueError, 'include changed problem inputs'):
            self.prepare()

    def test_no_same_problem_or_workspace_double_queue(self):
        self.prepare()
        with self.assertRaises(ValueError):
            self.prepare(entry='H03')
        plan = self.plan(Q); plan['workspace'] = self.plan()['workspace']
        with self.assertRaisesRegex(ValueError, 'unfinished experiment'):
            flow.prepare(self.root, plan)

    def test_independence_and_budget_validation(self):
        plan = self.plan(); plan['independent'] = False
        with self.assertRaisesRegex(ValueError, 'independent'):
            flow.prepare(self.root, plan)
        plan = self.plan(); plan['budget']['stage_ceiling_us'] = -1
        with self.assertRaisesRegex(ValueError, 'positive finite'):
            flow.prepare(self.root, plan)

    def test_gate_missing_false_nan_and_bool_as_number_fail(self):
        item = {'checks': [dict(path='time', op='le', value=10)]}
        for artifact in ({}, {'time': float('nan')}, {'time': True}, {'time': 11}):
            result = flow.gate_result(item, artifact)
            self.assertEqual(result['status'], 'fail')
            json.dumps(result, allow_nan=False)
        self.assertEqual(flow.gate_result(item, {'time': 9})['status'], 'pass')
        self.assertEqual(flow.gate_result({}, {})['status'], 'unassessed')

    def test_path_escape_and_symlink_rejected(self):
        plan = self.plan(); plan['inputs'] = ['../escape.py']
        with self.assertRaises(ValueError):
            flow.prepare(self.root, plan)
        plan = self.plan(); plan['metrics'] = '../escape.json'
        with self.assertRaises(ValueError):
            flow.prepare(self.root, plan)
        source = self.root / P / 'dev/probe.py'
        source.unlink(); source.symlink_to(self.root / Q / 'dev/probe.py')
        with self.assertRaisesRegex(ValueError, 'symlinked'):
            self.prepare()

    def test_transport_failure_is_uncertain_and_never_retried(self):
        path = self.prepare()
        with mock.patch.object(flow.subprocess, 'Popen', side_effect=OSError('connection dropped')):
            self.assertFalse(flow.execute(self.root, path))
        self.assertEqual(flow.read(path)['state'], 'uncertain')
        with self.assertRaisesRegex(ValueError, 'dispatch halted'):
            flow.dispatch(self.root)

    def test_zero_exit_without_receipt_cannot_report_success(self):
        path = self.prepare()
        with mock.patch.object(flow.subprocess, 'Popen') as popen:
            popen.return_value.wait.return_value = 0
            popen.return_value.pid = 42
            self.assertFalse(flow.execute(self.root, path))
        self.assertEqual(flow.read(path)['state'], 'uncertain')

    def test_dispatch_has_at_most_two_wrappers_and_runs_independent_jobs(self):
        import threading
        paths = [self.prepare(), self.prepare(problem=Q)]
        lock = threading.Lock()
        active = 0
        peak = 0
        rendezvous = threading.Barrier(2)
        def fake_execute(root, path):
            nonlocal active, peak
            with lock:
                active += 1; peak = max(peak, active)
            rendezvous.wait(timeout=3)
            item = flow.read(path); item['state'] = 'needs_analysis'; flow.save(path, item)
            with lock:
                active -= 1
            return True
        with mock.patch.object(flow, 'execute', side_effect=fake_execute):
            flow.dispatch(self.root)
        self.assertEqual(peak, 2)
        self.assertTrue(all(flow.read(p)['state'] == 'needs_analysis' for p in paths))

    def test_commit_failure_can_be_retried(self):
        path = self.prepare()
        flow.execute(self.root, path)
        original = flow.subprocess.run
        def fail_commit(command, **kwargs):
            if 'commit' in command:
                raise subprocess.CalledProcessError(1, command)
            return original(command, **kwargs)
        with mock.patch.object(flow.subprocess, 'run', side_effect=fail_commit):
            with self.assertRaises(subprocess.CalledProcessError):
                flow.finish(self.root, P, 'H02', 'conclusion', 'next')
        self.assertEqual(flow.read(path)['state'], 'analyzed')
        flow.finish(self.root, P, 'H02', 'conclusion', 'next')
        self.assertEqual(flow.read(path)['state'], 'done')


if __name__ == '__main__':
    unittest.main()
