#!/usr/bin/env python3
"""Set up/verify an isolated repository for a real sub-agent workflow rehearsal.

    python3 tools/tests/workflow_dry_run.py init /private/tmp/okc-owner-rehearsal
    # Start its real ready_queue.py worker; assign each synthetic problem to an agent.
    python3 tools/tests/workflow_dry_run.py verify /private/tmp/okc-owner-rehearsal

Only the temporary transport and GPU samples are mocked. Queue, Probe, SQLite,
Git, owner-written probes and result finalization run normally. No SSH is used.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
PROBLEMS = ('muse_dry_gain', 'muse_dry_regression', 'muse_dry_correctness')

MOCK_GPU = '''"""CPU-only deterministic GPU service for the rehearsal."""
import os
import time

def result(problem, entry):
    time.sleep(.25)
    table = {
        ('muse_dry_gain', 'H01'): (True, 98.5),
        ('muse_dry_gain', 'H02'): (True, 96.0),
        ('muse_dry_regression', 'H01'): (True, 112.0),
        ('muse_dry_correctness', 'H01'): (False, None),
        ('muse_dry_correctness', 'H02'): (True, 99.0),
    }
    valid, microseconds = table[(problem, entry)]
    return dict(correct=valid, candidate_us=microseconds, control_us=100.0,
                registers=64, local_bytes=0, ctas_per_sm=4,
                static_shared_bytes=128, estimated_static_shared_bytes=8)

class Timer:
    def __init__(self, measurement, reps=8):
        self.measurement, self.reps, self.overhead = measurement, reps, 2.0
    def _graph(self, label):
        return label
    def _replays(self, label, reps):
        key = 'candidate_us' if label == 'candidate' else 'control_us'
        return [self.measurement[key] + self.overhead]
'''

MOCK_TRANSPORT = '''#!/usr/bin/env python3
"""Fixture transport. Execute only CPU probes locally and emulate copy-back."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from probe_events import emit

root = Path(os.environ['OKC_DRY_RUN_ROOT']).resolve()
assert (root / 'DRY_RUN_ONLY').is_file()
assert sys.argv[1] == '--lock'
command = sys.argv[2:]
assert command[0] in ('python', 'python3') and command[1].startswith('muse_dry_')
command[0] = sys.executable
emit('syncing', source='mock_transport')
emit('waiting_gpu', source='mock_transport')
with (root / '.git/mock-gpu.lock').open('a+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    audit = root / '.git/mock-execution.jsonl'
    def record(kind):
        with audit.open('a') as output:
            output.write(json.dumps(dict(kind=kind, run_id=os.environ['OKC_RUN_ID'],
                                         at=time.monotonic(), pid=os.getpid())) + '\\n')
    record('start')
    emit('acquired', source='mock_transport')
    try:
        code = subprocess.call(command)
    finally:
        record('end')
        emit('released', source='mock_transport')
emit('copying_back', source='mock_transport')
source = Path('h100_out/runs') / os.environ['OKC_RUN_ID']
if source.is_dir():
    dest = Path('h100_out') / os.environ['OKC_WS'] / 'runs' / os.environ['OKC_RUN_ID']
    shutil.copytree(source, dest)
raise SystemExit(code)
'''

TASK = '''# Synthetic workflow rehearsal — no real GPU results

Own only this problem directory. Read root AGENTS.md and tools/h100/PROBES.md.
Use real queue add/wait/export/finish commands and path-limited commits. All
GPU values come from mock_gpu.result(PROBLEM, H_ID), never from Torch/CUDA.
Use Probe and mock_gpu.Timer with Probe.paired(..., "candidate", "control",
reps=8, timer=...). Call Probe.check for correctness before any timing.
Compiler padding is diagnostic: actual occupancy is the feasibility predicate.

Timing has one equally weighted synthetic load. Required complete-candidate
promotion is >=1.02x over the control, plus all synthetic correctness/scored
checks. Smaller valid gains remain useful for combination. A failed validity
check supplies no timing evidence. Interpret returned raw artifacts yourself.
All plans, logs and analysis must say MOCK/SYNTHETIC. No official judge sends.

Rounds assigned to this owner: {rounds}
{instructions}
'''


def init(root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / 'DRY_RUN_ONLY').write_text('Local transport and mocked GPU samples only.\n')
    (root / '.gitignore').write_text('h100_out/\nreports/\n__pycache__/\n*.pyc\n')
    for name in ('AGENTS.md', 'tools/h100/PROBES.md', 'tools/h100/ready_queue.py',
                 'tools/h100/probe.py', 'tools/h100/probe_events.py'):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, target)
    (root / 'tools/h100/mock_gpu.py').write_text(MOCK_GPU)
    (root / 'tools/h100/mock_transport.py').write_text(MOCK_TRANSPORT)
    (root / 'tools/h100/run.sh').write_text('exec python3 tools/h100/mock_transport.py "$@"\n')
    cases = [
        (PROBLEMS[0], 'H01 then H02', 'H01 tests the first candidate. After interpreting H01, independently preregister H02 as a full synthetic combined candidate, with explicit correctness and promotion checks.'),
        (PROBLEMS[1], 'H01 only', 'Test one complete synthetic implementation. Decide from its measured correctness, resource diagnostics and timing; do not invent extra variants.'),
        (PROBLEMS[2], 'H01 then H02', 'H01 tests the initial implementation. If it is invalid, finalize its evidence before registering a corrected H02 with the same target; treat a validity failure separately from performance.'),
    ]
    for problem, rounds, instructions in cases:
        folder = root / problem
        (folder / 'dev/queue').mkdir(parents=True)
        (folder / 'TASK.md').write_text(TASK.format(rounds=rounds, instructions=instructions))
        (folder / 'EXPERIMENTS.md').write_text('# SYNTHETIC experiment log\n\n## Backlog\n\nAwaiting owner design and mocked measurements.\n')
    guard = root / '.guard-bin'
    guard.mkdir()
    for command in ('ssh', 'rsync', 'okc', 'nvidia-smi', 'curl', 'wget'):
        script = guard / command
        script.write_text('#!/bin/sh\nprintf "%s\\n" "$0" >> "$OKC_DRY_RUN_ROOT/.git/forbidden-invocations"\nexit 99\n')
        script.chmod(0o755)
    git = ['git', '-C', str(root)]
    for args in (['init', '-q', '-b', 'okc-optimization'], ['config', 'user.name', 'Workflow Dry Run'],
                 ['config', 'user.email', 'dry-run@example.invalid'], ['add', '.'], ['commit', '-qm', 'Initialize isolated mocked workflow']):
        subprocess.run(git + args, check=True)
    baseline = dict(production_revision=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
                    source_sha256={n: hashlib.sha256((root / 'tools/h100' / n).read_bytes()).hexdigest() for n in ('ready_queue.py', 'probe.py', 'probe_events.py')})
    (root / '.git/production-baseline.json').write_text(json.dumps(baseline, indent=2) + '\n')
    # Create schema before concurrent owners/worker start.
    sys.path.insert(0, str(root / 'tools/h100'))
    from ready_queue import ReadyQueue
    ReadyQueue(root).close()
    print(root)


def verify(root):
    root = root.resolve()
    assert (root / 'DRY_RUN_ONLY').is_file()
    assert not (root / '.git/forbidden-invocations').exists(), 'forbidden external tool invoked'
    baseline = json.loads((root / '.git/production-baseline.json').read_text())
    for name, expected_sha in baseline['source_sha256'].items():
        assert hashlib.sha256((root / 'tools/h100' / name).read_bytes()).hexdigest() == expected_sha, 'production source diverged'
        original = subprocess.check_output(['git', '-C', str(REPO), 'show', f"{baseline['production_revision']}:tools/h100/{name}"])
        assert hashlib.sha256(original).hexdigest() == expected_sha, 'baseline did not use committed production code'
    db = sqlite3.connect(root / '.git/okc-h100-queue.sqlite3')
    db.row_factory = sqlite3.Row
    jobs = db.execute('SELECT * FROM jobs ORDER BY added_at').fetchall()
    assert len(jobs) == 5, f'expected five owned experiments, got {len(jobs)}'
    expected = {f'{p}/{entry}' for p, entries in ((PROBLEMS[0], ['H01', 'H02']), (PROBLEMS[1], ['H01']), (PROBLEMS[2], ['H01', 'H02'])) for entry in entries}
    assert {j['experiment'] for j in jobs} == expected
    summary = []
    analyzed = {}
    for job in jobs:
        assert job['state'] in ('completed', 'failed')
        analysis = db.execute('SELECT * FROM analyses WHERE job_id=?', (job['id'],)).fetchone()
        assert analysis and analysis['completed_at'], 'owner did not finish'
        analyzed[job['experiment']] = analysis['completed_at']
        manifest = json.loads(job['manifest'])
        folder = root / manifest['problem'] / 'dev/results' / manifest['experiment']
        result = json.loads((folder / 'probe-result.json').read_text())
        assert result['script_sha256'] == manifest['script_sha256']
        frozen_log = subprocess.check_output(['git', '-C', str(root), 'show', f"{job['revision']}:{manifest['problem']}/EXPERIMENTS.md"], text=True)
        assert '- Result: pending.' in frozen_log and '- Analysis: pending.' in frozen_log
        receipt = json.loads((folder / 'run.json').read_text())
        assert receipt['revision'] == job['revision'] and receipt['id'] == job['id']
        log = (root / manifest['problem'] / 'EXPERIMENTS.md').read_text()
        assert '- Result: pending.' not in log and '- Analysis: pending.' not in log
        summary.append(dict(experiment=job['experiment'], owner=manifest['owner'],
                            returncode=job['returncode'], outcome=result['outcome'],
                            decision=analysis['decision'], analysis=analysis['analysis']))
    for job in jobs:
        problem, entry = job['experiment'].split('/')
        if entry == 'H02':
            assert dt.datetime.fromisoformat(job['added_at']) > dt.datetime.fromisoformat(analyzed[problem + '/H01']), 'next round queued before interpreting prior round'
    commits = subprocess.check_output(['git', '-C', str(root), 'rev-list', '--reverse', 'HEAD'], text=True).splitlines()
    for commit in commits[1:]:
        names = subprocess.check_output(['git', '-C', str(root), 'diff-tree', '--no-commit-id', '--name-only', '-r', commit], text=True).splitlines()
        assert names and len({n.split('/')[0] for n in names}) == 1
        assert names[0].split('/')[0] in PROBLEMS, 'owner committed outside assigned problem'
    assert next(s for s in summary if s['experiment'] == PROBLEMS[2] + '/H01')['outcome'] == 'invalid_probe'
    invalid = root / PROBLEMS[2] / 'dev/results/H01/probe-result.json'
    assert not json.loads(invalid.read_text())['timings'], 'invalid probe was timed'
    overlap = False
    for job in jobs:
        complete = db.execute("SELECT received_at FROM events WHERE job_id=? AND json_extract(payload, '$.stage') IN ('completed','failed') ORDER BY seq LIMIT 1", (job['id'],)).fetchone()[0]
        for other in jobs:
            if other['experiment'].split('/')[0] != job['experiment'].split('/')[0]:
                acquired = db.execute("SELECT received_at FROM events WHERE job_id=? AND json_extract(payload, '$.stage')='acquired' ORDER BY seq LIMIT 1", (other['id'],)).fetchone()[0]
                overlap |= complete < acquired < analyzed[job['experiment']]
    assert overlap, 'did not observe independent execution during another owner analysis'
    live = set()
    audit = [json.loads(line) for line in (root / '.git/mock-execution.jsonl').read_text().splitlines()]
    for event in audit:
        if event['kind'] == 'start':
            assert not live, 'mock GPU executions overlapped'
            live.add(event['run_id'])
        else:
            live.remove(event['run_id'])
    assert not live and len(audit) == 10
    assert not subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain']).strip(), 'fixture worktree dirty'
    db.close()
    return dict(mocked=True, production_revision=baseline['production_revision'],
                experiments=len(summary), owners=len({s['owner'] for s in summary}),
                serialized_execution=True, execution_overlapped_other_owner_analysis=overlap,
                preregistered_inputs_verified=True, scoped_commits_verified=True,
                prior_analysis_before_followup=True, forbidden_external_invocations=0, worktree_clean=True,
                source_sha256=baseline['source_sha256'], results=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['init', 'verify'])
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    if args.action == 'init':
        init(args.root)
    else:
        print(json.dumps(verify(args.root), indent=2))


if __name__ == '__main__':
    main()
