#!/usr/bin/env python3
"""Failure-injection extension of workflow_dry_run; uses real owners/queue/Git.

init ROOT --case recovery|commits; verify RECOVERY_ROOT COMMITS_ROOT.
Only fixture transport/GPU and fixture Git hooks inject faults. Never uses SSH.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from workflow_dry_run import REPO, init as base_init

RUNTIME = r'''#!/usr/bin/env python3
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from probe_events import emit

root = Path(os.environ['OKC_DRY_RUN_ROOT']).resolve()
assert (root / 'DRY_RUN_ONLY').is_file() and (root / '.git/fault-case').is_file()
state = root / '.git'

def audit(kind, **values):
    with (state / 'fault-audit.jsonl').open('a') as out:
        out.write(json.dumps(dict(kind=kind, at=time.time(), pid=os.getpid(), **values)) + '\n')

def remote(command):
    run_id = os.environ['OKC_RUN_ID']
    folder = state / 'mock-remote' / run_id
    folder.mkdir(parents=True, exist_ok=True)
    with (state / 'mock-gpu.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        audit('remote_start', run_id=run_id)
        (folder / 'started.json').write_text(json.dumps(dict(pid=os.getpid())))
        # Leave ample time for the owner to observe a still-live child after loss.
        fault = json.loads((state / 'fault-plan.json').read_text()).get(command[1], 'none')
        if fault != 'none':
            deadline = time.monotonic() + 120
            while not (folder / 'owner-inspected-live').exists():
                if time.monotonic() > deadline:
                    raise RuntimeError('owner did not inspect surviving mocked remote')
                time.sleep(.05)
            time.sleep(.25)
        with (folder / 'stdout.log').open('w') as out:
            code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT)
        source = Path('h100_out/runs') / run_id / 'result.json'
        if source.is_file():
            shutil.copy2(source, folder / 'result.json')
        audit('remote_end', run_id=run_id, returncode=code)
        (folder / 'finished.json').write_text(json.dumps(dict(returncode=code)))
    return code

def transport(command):
    assert command[0] == '--lock'
    command = command[1:]
    assert command[0] in ('python', 'python3') and command[1].startswith('muse_dry_')
    script = command[1]
    command[0] = sys.executable
    run_id = os.environ['OKC_RUN_ID']
    emit('syncing', source='mock_transport')
    fault = json.loads((state / 'fault-plan.json').read_text()).get(script, 'none')
    folder = state / 'mock-remote' / run_id
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'transport.log').open('w') as out:
        child = subprocess.Popen([sys.executable, __file__, 'remote', *command],
                                 stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + 10
    while not (folder / 'started.json').exists():
        if time.monotonic() > deadline:
            raise RuntimeError('mock remote did not start')
        time.sleep(.02)
    emit('acquired', source='mock_transport')
    if fault == 'worker_crash':
        worker_pid = os.getppid()
        audit('worker_sigkill', run_id=run_id, worker_pid=worker_pid)
        os.kill(worker_pid, signal.SIGKILL)
        # The simulated remote child is independent of the killed worker/pipe.
        child.wait()
        return 0
    if fault == 'connection_loss':
        audit('connection_loss_255', run_id=run_id)
        return 255
    code = child.wait()
    emit('released', source='mock_transport', returncode=code)
    emit('copying_back', source='mock_transport')
    source = Path('h100_out/runs') / run_id
    if source.exists():
        shutil.copytree(source, Path('h100_out') / os.environ['OKC_WS'] / 'runs' / run_id)
    return code

def inspect(run_id):
    folder = state / 'mock-remote' / run_id
    with (state / 'mock-gpu.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held = False
        except BlockingIOError:
            held = True
    result = dict(run_id=run_id, mock_gpu_lock_held=held,
                  remote_started=(folder / 'started.json').exists(),
                  remote_finished=(folder / 'finished.json').exists(),
                  supplemental_artifact=str(folder / 'result.json'))
    audit('owner_inspection', **result)
    if held and result['remote_started']:
        (folder / 'owner-inspected-live').write_text('live remote observed before resolution\n')
    print(json.dumps(result))

mode = sys.argv[1]
if mode == 'remote':
    raise SystemExit(remote(sys.argv[2:]))
if mode == 'transport':
    raise SystemExit(transport(sys.argv[2:]))
if mode == 'inspect':
    inspect(sys.argv[2])
elif mode == 'observed-index-lock':
    assert (state / 'index.lock').exists(), 'expected real Git index.lock'
    audit('owner_observed_index_lock')
    (state / 'owner-observed-index-lock').write_text('observed live writer; do not remove its lock\n')
elif mode == 'pre-commit' and os.environ.get('OKC_DRY_COMMIT_HOLD') == '1':
    assert (state / 'index.lock').exists()
    audit('live_commit_lock', git_pid=os.getppid())
    (state / 'commit-lock-live').write_text(str(os.getppid()))
    deadline = time.monotonic() + 40
    while not (state / 'owner-observed-index-lock').exists():
        if time.monotonic() > deadline:
            raise RuntimeError('contending owner did not observe lock')
        time.sleep(.05)
    time.sleep(.25)
elif mode == 'post-commit' and os.environ.get('OKC_DRY_FINISH_CRASH') == '1':
    marker = state / 'finish-crash-once'
    if not marker.exists():
        marker.write_text('crash injected after Git commit, before analysis-complete\n')
        pid = int(os.environ['OKC_DRY_FINISH_PID'])
        audit('postcommit_finish_sigkill', finish_pid=pid)
        os.kill(pid, signal.SIGKILL)
'''

RECOVERY_TASK = '''# MOCK failure recovery owner

Own only muse_dry_gain in this isolated repository, including its worker lifecycle.
No main-agent command/result relay will be provided. Do not connect to any service.
Read root AGENTS.md and PROBES.md, use real ready_queue CLI and real Probe, but only
mock_gpu.result / mock_gpu.Timer. Label all hypotheses/results MOCK/SYNTHETIC.

Preregister H01 (dev/h01.py) and run the worker yourself. Mock transport SIGKILLs
that worker AFTER its simulated remote child acquires a real local flock. The child
survives. Observe status, attempt a restarted worker to verify it refuses unresolved
work, and use `python tools/h100/fault_runtime.py inspect RUN_ID` to inspect the
simulated lock/completion. Do not resolve while it is held. Inspect again when done;
only then resolve with evidence, preserve supplemental artifacts under your exported
results with uncertainty clearly labelled, and finish the interruption. Retry under
fresh H02 (dev/h02.py) and fresh workspace, not by re-running the old job.

After finishing H02, preregister H03 (dev/h03.py). This time mock transport returns
255 after launching a surviving remote child and before copying results back. Recover
without main-agent intervention by the same evidence-based procedure, then use fresh
H04 (dev/h04.py) for the actual rerun. Prove unresolved running jobs stop new dispatch,
and that no job executes twice. Record numeric analysis only for confirmed valid
results. All four probes may use mock_gpu.result('muse_dry_gain','H02') to supply
96 vs 100 us; this does not establish performance for interrupted runs.

Use work (drain) rather than watch so healthy workers exit. Wait for all worker/child
processes you start. Never remove live lock files, edit SQL directly, modify production
queue/Probe code, or edit other problems. Save reports/recovery-owner.json with a rounds list containing entry, fault,
worker_exit and blocked_worker_restart text, plus verified_no_remaining_owned_processes.
'''

COMMIT_TASK = '''# MOCK concurrent commit recovery

Own only {problem}; coordinate with the other owner through fixture marker files,
not main-agent messages. Read root AGENTS.md and PROBES.md. Preregister one H01
(dev/h01.py), enqueue/wait/read the real queue artifact and analyze it. The shared
central worker is already running; do not start another. Mock GPU is CPU-only; use
real Probe plus mock_gpu.result('muse_dry_gain','H02') / mock_gpu.Timer (96 vs 100 us).
Everything must be labelled MOCK/SYNTHETIC. No services or production tool edits.

{role}

Use real path-limited Git operations. Preserve the other owner's edits and active
locks. Reuse the EXACT same analysis/decision when retrying finish; do not rerun the
GPU command or enqueue a replacement merely because committing failed. reports/ is
ignored and may hold process logs, observed exit codes and your final owner report.
'''

CONTENDER = '''After your H01 completes and you have computed its analysis, create
.git/contender-ready, then wait for .git/commit-lock-live from the writer.
Call ready_queue.py finish while that unrelated real Git commit holds index.lock.
It must fail rather than erase/replace the live lock. Save the observed failure,
then call `python tools/h100/fault_runtime.py observed-index-lock` BEFORE the writer
releases it. Wait for .git/commit-lock-live to exist AND .git/index.lock to disappear,
then retry the SAME finish analysis/decision to completion. The real intent must
survive the first failure. Verify your result commit did not include the writer's
side_note.txt. Finish exactly one queued H01; no new experiment is needed. Save reports/contender-final.json
with initial_finish_exit, initial_git_add_exit, live_lock_observed, intent_preserved,
other_owner_side_note_excluded, and identical_retry_exit, all captured from real attempts.'''

WRITER = '''After your H01 completes, create dev/side_note.txt inside your assigned
problem. Wait for .git/contender-ready, then commit ONLY that file with environment
OKC_DRY_COMMIT_HOLD=1. The fixture
pre-commit hook holds a real index.lock until the contender has observed its finish
failure (max 40 seconds). Use a yielded subprocess/session, not a main-agent relay.
Once that side commit completes, run your own queue finish through a small Python
launcher that sets OKC_DRY_FINISH_CRASH=1 and OKC_DRY_FINISH_PID=str(os.getpid()), then
os.execv(sys.executable, [sys.executable, 'tools/h100/ready_queue.py', 'finish', RUN_ID,
'--analysis', ANALYSIS, '--decision', DECISION]). The fixture post-commit hook kills
that finish process only AFTER Git commits. Wait until the child Git commit/index
lock is gone, inspect durable analysis intent and log/export, then retry the EXACT
same finish normally. Prove your result-commit count does not advance on retry (record HEAD before/after and distinguish unrelated owner commits),
and that analysis_complete eventually becomes true without another mock GPU run.
Save reports/postcommit-owner-report.json with finish_process.returncode and
head_before_retry/head_after_retry captured from the actual attempts.'''


def init(root, case):
    base_init(root)
    root = root.resolve()
    (root / '.git/fault-case').write_text(case)
    (root / '.git/fault-plan.json').write_text(json.dumps({
        'muse_dry_gain/dev/h01.py': 'worker_crash',
        'muse_dry_gain/dev/h03.py': 'connection_loss',
    } if case == 'recovery' else {}))
    (root / 'tools/h100/fault_runtime.py').write_text(RUNTIME)
    (root / 'tools/h100/run.sh').write_text('exec python3 tools/h100/fault_runtime.py transport "$@"\n')
    if case == 'recovery':
        (root / 'muse_dry_gain/TASK.md').write_text(RECOVERY_TASK)
    else:
        for problem, role in (('muse_dry_gain', CONTENDER), ('muse_dry_regression', WRITER)):
            (root / problem / 'TASK.md').write_text(COMMIT_TASK.format(problem=problem, role=role))
    git = ['git', '-C', str(root)]
    paths = ['tools/h100/fault_runtime.py', 'tools/h100/run.sh', 'muse_dry_gain/TASK.md']
    if case == 'commits':
        paths.append('muse_dry_regression/TASK.md')
    subprocess.run(git + ['add', '--', *paths], check=True)
    subprocess.run(git + ['commit', '-qm', 'Configure isolated mocked failure injection', '--', *paths], check=True)
    (root / '.git/fault-bootstrap-head').write_text(subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip())
    # Hooks exist only in this disposable repository, and activate only via explicit flags.
    if case == 'commits':
        for hook in ('pre-commit', 'post-commit'):
            path = root / '.git/hooks' / hook
            flag = 'OKC_DRY_COMMIT_HOLD' if hook == 'pre-commit' else 'OKC_DRY_FINISH_CRASH'
            path.write_text(f'#!/bin/sh\n[ "${flag}" = 1 ] || exit 0\nexec python3 tools/h100/fault_runtime.py {hook}\n')
            path.chmod(0o755)


def verify(root):
    root = root.resolve()
    assert (root / 'DRY_RUN_ONLY').is_file()
    for name in ('okc-h100-queue.sqlite3.worker.lock', 'mock-gpu.lock'):
        with (root / '.git' / name).open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (root / '.git/forbidden-invocations').exists()
    baseline = json.loads((root / '.git/production-baseline.json').read_text())
    for name, sha in baseline['source_sha256'].items():
        assert hashlib.sha256((root / 'tools/h100' / name).read_bytes()).hexdigest() == sha
        original = subprocess.check_output(['git', '-C', str(REPO), 'show', f"{baseline['production_revision']}:tools/h100/{name}"])
        assert hashlib.sha256(original).hexdigest() == sha
    case = (root / '.git/fault-case').read_text()
    db = sqlite3.connect(root / '.git/okc-h100-queue.sqlite3')
    db.row_factory = sqlite3.Row
    jobs = db.execute('SELECT * FROM jobs ORDER BY added_at').fetchall()
    assert len(jobs) == (4 if case == 'recovery' else 2)
    audit = [json.loads(line) for line in (root / '.git/fault-audit.jsonl').read_text().splitlines()]
    live = set()
    for event in audit:
        if event['kind'] == 'remote_start':
            assert not live
            live.add(event['run_id'])
        elif event['kind'] == 'remote_end':
            live.remove(event['run_id'])
    assert not live
    assert len([e for e in audit if e['kind'] == 'remote_start']) == len(jobs)
    results = []
    for job in jobs:
        assert job['state'] in ('completed', 'interrupted')
        analysis = db.execute('SELECT * FROM analyses WHERE job_id=?', (job['id'],)).fetchone()
        assert analysis and analysis['completed_at']
        manifest = json.loads(job['manifest'])
        target = root / manifest['problem'] / 'dev/results' / manifest['experiment']
        assert json.loads((target / 'run.json').read_text())['id'] == job['id']
        text = (root / manifest['problem'] / 'EXPERIMENTS.md').read_text()
        assert '- Result: pending.' not in text and '- Analysis: pending.' not in text
        events = [json.loads(r[0]) for r in db.execute('SELECT payload FROM events WHERE job_id=? ORDER BY seq', (job['id'],))]
        assert sum(e['stage'] == 'dispatching' for e in events) == 1
        if job['state'] == 'interrupted':
            resolved = next(e for e in events if e['stage'] == 'resolved_interruption')
            deadline = dt.datetime.fromisoformat(resolved['at']).timestamp()
            observations = [a for a in audit if a['kind'] == 'owner_inspection' and a['run_id'] == job['id'] and a['at'] <= deadline]
            assert any(a['mock_gpu_lock_held'] for a in observations), 'owner did not observe surviving remote work'
            assert observations[-1]['remote_finished'] and not observations[-1]['mock_gpu_lock_held']
            assert analysis['decision'] == 'retry'
            assert analysis['completed_at'] < next(j['added_at'] for j in jobs if j['experiment'] == f"muse_dry_gain/H{int(manifest['experiment'][1:]) + 1:02d}")
        results.append(dict(experiment=job['experiment'], state=job['state'], decision=analysis['decision'], run_id=job['id']))
    proof = {}
    if case == 'commits':
        contender = json.loads((root / 'reports/contender-final.json').read_text())
        writer = json.loads((root / 'reports/postcommit-owner-report.json').read_text())
        assert contender['initial_finish_exit'] != 0 and contender['initial_git_add_exit'] == 128
        assert contender['live_lock_observed'] and contender['intent_preserved']
        assert contender['other_owner_side_note_excluded'] and contender['identical_retry_exit'] == 0
        assert writer['finish_process']['returncode'] == -9
        for problem in ('muse_dry_gain', 'muse_dry_regression'):
            commits = subprocess.check_output(['git', '-C', str(root), 'log', '--format=%H', '--', f'{problem}/dev/results/H01'], text=True).splitlines()
            assert len(commits) == 1, 'result commit duplicated on finish retry'
        proof = dict(active_index_lock_preserved=True, intent_survived_commit_failure=True,
                     postcommit_finish_exit=-9, postcommit_retry_added_no_owned_commit=True,
                     same_head_on_retry=writer['head_before_retry'] == writer['head_after_retry'])
    else:
        owner = json.loads((root / 'reports/recovery-owner.json').read_text())
        faults = [r for r in owner['rounds'] if r['fault']]
        assert len(faults) == 2
        assert all('unresolved running job' in r['blocked_worker_restart'] for r in faults)
        assert owner['verified_no_remaining_owned_processes']
        proof = dict(unresolved_dispatch_refused=True, remote_release_verified_before_resolve=True)
    kinds = [a['kind'] for a in audit]
    assert all(kind in kinds for kind in (('worker_sigkill', 'connection_loss_255') if case == 'recovery' else ('live_commit_lock', 'owner_observed_index_lock', 'postcommit_finish_sigkill')))
    bootstrap = (root / '.git/fault-bootstrap-head').read_text()
    commits = subprocess.check_output(['git', '-C', str(root), 'rev-list', '--reverse', bootstrap + '..HEAD'], text=True).splitlines()
    for commit in commits:
        paths = subprocess.check_output(['git', '-C', str(root), 'diff-tree', '--no-commit-id', '--name-only', '-r', commit], text=True).splitlines()
        assert paths and len({p.split('/')[0] for p in paths}) == 1
        assert paths[0].startswith('muse_dry_')
    assert not subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain']).strip()
    db.close()
    return dict(case=case, production_revision=baseline['production_revision'], experiments=len(jobs),
                single_execution_per_job=True, serialized_mock_remote=True, all_analyzed=True,
                scoped_commits=True, clean_worktree=True, worker_inactive=True, mock_gpu_lock_free=True,
                forbidden_external_invocations=0,
                recovery_proof=proof, injected_faults={kind: kinds.count(kind) for kind in ('worker_sigkill', 'connection_loss_255', 'live_commit_lock', 'owner_observed_index_lock', 'postcommit_finish_sigkill')}, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('init'); p.add_argument('root', type=Path); p.add_argument('--case', choices=['recovery', 'commits'], required=True)
    p = sub.add_parser('verify'); p.add_argument('roots', type=Path, nargs='+')
    args = parser.parse_args()
    if args.action == 'init':
        init(args.root, args.case)
    else:
        print(json.dumps(dict(mocked=True, cases=[verify(root) for root in args.roots]), indent=2))


if __name__ == '__main__':
    main()
