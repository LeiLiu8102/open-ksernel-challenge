#!/usr/bin/env python3
"""Local, stdlib-only experiment spool. See docs/WORKFLOW.md."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from datetime import datetime
import argparse
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PROBLEMS = tuple(sorted(p.name for p in ROOT.glob('muse_*') if (p / 'TASK.md').is_file()))
PT = ZoneInfo('America/Los_Angeles')


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local(root, name):
    root = root.resolve()
    path = root / name
    if Path(name).is_absolute() or '..' in Path(name).parts or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'path escapes repository: {name}')
    if any(p.is_symlink() for p in [path, *path.parents] if p.is_relative_to(root)):
        raise ValueError(f'symlinked path: {name}')
    return path


@contextmanager
def mutex(root, name):
    folder = root / '.scratch/workflow'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'{name} already held; the active dispatcher will pick up ready jobs')
        yield


def records(root):
    return sorted(root.glob('muse_*/dev/runs/H*/record.json'))


def read(path):
    return json.loads(path.read_text())


def prepare(root, spec):
    with mutex(root, 'state.lock'):
        return _prepare(root, spec)


def _prepare(root, spec):
    problem, entry = spec['problem'], spec['entry']
    if problem not in PROBLEMS or not re.fullmatch(r'H\d+', entry):
        raise ValueError('known problem and a fresh H-number required')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', spec['workspace']):
        raise ValueError('invalid globally unique workspace')
    for key in ('owner', 'hypothesis', 'decision_question', 'gate'):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ValueError(f'{key} must explain this experiment')
    if spec.get('independent') is not True:
        raise ValueError('only decision-independent, reviewed experiments can enter the ready queue')
    if spec.get('stage') not in ('A', 'B', 'probe', 'candidate'):
        raise ValueError('stage must be A, B, probe or candidate')
    if spec['stage'] in ('A', 'B'):
        budget = spec.get('budget', {})
        for key in ('complete_ceiling_us', 'stage_ceiling_us'):
            if not isinstance(budget.get(key), (int, float)) or not math.isfinite(budget[key]) or budget[key] <= 0:
                raise ValueError(f'positive finite budget.{key} required')
        if budget['stage_ceiling_us'] > budget['complete_ceiling_us'] or not budget.get('derivation'):
            raise ValueError('stage budget must fit complete ceiling and include its derivation/overlap assumptions')
    local(root, spec.get('metrics', 'benchmark.json'))
    for check in spec.get('checks', []):
        if check.get('op') not in ('eq', 'le', 'ge') or not isinstance(check.get('path'), str) or 'value' not in check:
            raise ValueError('each check requires path, op eq/le/ge, and value')
    command = spec.get('command')
    if not isinstance(command, list) or not command or not all(isinstance(v, str) and v for v in command):
        raise ValueError('command must be a non-empty argv array')
    if not spec.get('inputs') or len(spec['inputs']) != len(set(spec['inputs'])):
        raise ValueError('list the candidate/probe and every changed or untracked imported source once in inputs')
    for name in spec['inputs']:
        if not name.startswith(problem + '/') or not local(root, name).is_file() or '/dev/runs/' in name:
            raise ValueError('inputs must be files owned by this problem, outside dev/runs')
    # A source snapshot is HEAD plus explicit input overlays. Never silently omit dirty helpers.
    dirty = git(root, 'diff', '--name-only', 'HEAD').decode().splitlines()
    untracked = git(root, 'ls-files', '--others', '--exclude-standard').decode().splitlines()
    missing = [p for p in dirty + untracked if Path(p).suffix in ('.py', '.sh', '.cu', '.cuh') and '/dev/runs/' not in p and (p.startswith(problem + '/') or p.startswith('tools/')) and p not in spec['inputs']]
    if missing:
        raise ValueError('commit shared sources or include changed problem inputs first: ' + ', '.join(missing))
    log = local(root, problem + '/EXPERIMENTS.md')
    text = log.read_text()
    ids = [int(n) for n in re.findall(r'^## H(\d+)\b', text, re.M)]
    if ids and int(entry[1:]) != max(ids) + 1:
        raise ValueError(f'next entry must be H{max(ids) + 1:02d}')
    if re.search(r'^## H\d+\b(?:(?!^## ).)*^- Result: pending\.', text, re.M | re.S):
        raise ValueError('finish the existing pending experiment for this problem first')
    for path in records(root):
        item = read(path)
        if item['state'] == 'done' and item['problem'] == problem and git(root, 'status', '--porcelain', '--', str(path.relative_to(root))).strip():
            raise ValueError('previous finish was interrupted before commit; retry its finish command')
        if (item['state'] != 'done' and item['problem'] == problem) or item['workspace'] == spec['workspace']:
            raise ValueError('problem/workspace already has an unfinished experiment')
    folder = local(root, f'{problem}/dev/runs/{entry}')
    if folder.exists():
        raise ValueError('run folder already exists; never overwrite evidence')
    item = dict(spec, schema_version=1, revision=git(root, 'rev-parse', 'HEAD').decode().strip(),
                state='ready', prepared_at=time.time(), hashes={}, overlays=[])
    folder.mkdir(parents=True)
    item['state'] = 'preparing'
    save(folder / 'record.json', item)
    try:
        for name in spec['inputs']:
            source = local(root, name)
            item['hashes'][name] = digest(source)
            try:
                existing = git(root, 'show', f"{item['revision']}:{name}")
            except subprocess.CalledProcessError:
                existing = None
            if existing != source.read_bytes():
                target = folder / 'inputs' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                item['overlays'].append(name)
        item['run_id'] = f"{problem}-{entry}-{int(item['prepared_at'])}"
        setting = json.dumps({k: spec[k] for k in spec if k not in ('hypothesis',)}, indent=2)
        section = (f"\n## {entry} — {spec['decision_question']}\n\n"
                   f"- Date: {datetime.now(PT).strftime('%Y-%m-%d')} PT\n"
                   f"- Hypothesis: {spec['hypothesis']}\n"
                   f"- Setting: frozen HEAD `{item['revision']}` plus hashed inputs in `dev/runs/{entry}/record.json`; "
                   f"command dispatched via `tools/h100/run.sh --lock`.\n\n```json\n{setting}\n```\n\n"
                   '- Result: pending.\n- Analysis: pending.\n')
        log.write_text(text.rstrip() + '\n' + section)
        item['state'] = 'ready'
        save(folder / 'record.json', item)  # ready becomes visible only after preregistration
    except BaseException:
        log.write_text(text)
        shutil.rmtree(folder)
        raise
    return folder / 'record.json'


def freeze(root, item, target, folder):
    archive = git(root, 'archive', item['revision'])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if member.name.startswith('/') or '..' in parts or member.issym() or member.islnk():
                raise ValueError('unsafe archive member')
            # Old experiment receipts are not part of the runtime tree.
            if 'dev' in parts and 'runs' in parts:
                continue
            if member.isfile():
                out = target / member.name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(tar.extractfile(member).read())
                out.chmod(member.mode)
    for name, sha in item['hashes'].items():
        source = local(folder / 'inputs', name) if name in item['overlays'] else local(target, name)
        if digest(source) != sha:
            raise ValueError(f'frozen input changed: {name}')
        if name in item['overlays']:
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)


def gate_result(item, artifact):
    checks = item.get('checks', [])
    if not checks:
        return {'status': 'unassessed', 'reason': 'AI must interpret raw evidence; no machine checks registered'}
    results = []
    for check in checks:
        try:
            value = artifact
            for key in check['path'].split('.'):
                value = value[key]
            expected = check['value']
            op = check['op']
            if op == 'eq':
                passed = type(value) is type(expected) and value == expected
            elif op in ('le', 'ge') and type(value) in (int, float) and type(expected) in (int, float) and math.isfinite(value) and math.isfinite(expected):
                passed = value <= expected if op == 'le' else value >= expected
            else:
                passed = False
            try:
                json.dumps(value, allow_nan=False)
            except (ValueError, TypeError):
                value, passed = repr(value), False
            results.append(dict(check, actual=value, passed=passed))
        except (KeyError, TypeError):
            results.append(dict(check, passed=False, error='missing/invalid metric'))
    return {'status': 'pass' if all(r['passed'] for r in results) else 'fail', 'checks': results}


def execute(root, record):
    item = read(record)
    folder = record.parent
    item.update(state='running', started_at=time.time())
    save(record, item)
    # Working tree and other agents may now change freely: execution uses a frozen copy.
    try:
        with tempfile.TemporaryDirectory(prefix='okc-flow-') as temporary:
            snapshot = Path(temporary).resolve()
            freeze(root, item, snapshot, folder)
            env = os.environ.copy()
            env['OKC_WS'] = item['workspace']
            command = ['sh', str(snapshot / 'tools/h100/run.sh'), '--lock', 'python',
                       'tools/h100/experiment.py', item['run_id'], '--', *item['command']]
            with (folder / 'stdout.log').open('w') as output:
                proc = subprocess.Popen(command, cwd=snapshot, env=env, stdout=output, stderr=subprocess.STDOUT)
                item['local_pid'] = proc.pid
                save(record, item)
                code = proc.wait()
            returned = snapshot / 'h100_out' / item['workspace']
            # Preserve all returned data outside Git before deleting the source snapshot.
            if returned.is_dir():
                kept = local(root, f"h100_out/{item['workspace']}")
                shutil.copytree(returned, kept, dirs_exist_ok=True)
            # Commit only small receipts/metrics; large dumps stay in ignored h100_out/.
            for name in (item.get('metrics', 'benchmark.json'), f"workflow/{item['run_id']}/execution.json"):
                source = local(returned, name)
                if source.is_file():
                    if source.stat().st_size > 2 * 1024 * 1024:
                        raise ValueError('metric/receipt exceeds 2 MiB; summarize it before archiving')
                    dest = local(folder / 'artifacts', name)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, dest)
            receipt_path = folder / 'artifacts/workflow' / item['run_id'] / 'execution.json'
            receipt = read(receipt_path) if receipt_path.is_file() else {}
            item.update(returncode=code, execution=receipt, finished_at=time.time())
            item['wall_seconds'] = item['finished_at'] - item['started_at']
            item['state'] = 'needs_analysis' if receipt.get('run_id') == item['run_id'] and receipt.get('command') == item['command'] and 'released_at' in receipt else 'uncertain'
            metric_name = item.get('metrics', 'benchmark.json')
            metrics = local(folder / 'artifacts', metric_name)
            item['gate_result'] = gate_result(item, read(metrics) if metrics.is_file() else {})
            if metrics.is_file():
                summary = read(metrics)
                item['summary'] = {k: summary[k] for k in ('complete', 'checks_passed', 'geomean_speedup') if k in summary and (type(summary[k]) is bool or type(summary[k]) in (int, float) and math.isfinite(summary[k]))}
            if code != 0:
                item['gate_result']['status'] = 'fail'
    except Exception as exc:
        # Malformed metrics after a confirmed release are failed evidence, not an unknown live task.
        confirmed = item.get('state') == 'needs_analysis'
        item.update(state='needs_analysis' if confirmed else 'uncertain', error=f'{type(exc).__name__}: {exc}', finished_at=time.time())
        if confirmed:
            item['gate_result'] = {'status': 'fail', 'reason': 'invalid or missing experiment evidence'}
    save(record, item)
    print(f"{item['problem']} {item['entry']}: {item['state']} (see {record.parent})", flush=True)
    return item['state'] != 'uncertain'


def dispatch(root, watch=False):
    # Single dispatcher per checkout. Two wrappers allow one holder + one waiter;
    # all actual GPU access still passes through the existing remote flock.
    with mutex(root, 'dispatch.lock'), ThreadPoolExecutor(max_workers=2) as pool:
        active = {}
        halted = False
        announced_idle = False
        while True:
            items = [(p, read(p)) for p in records(root)]
            if any(i['state'] in ('running', 'uncertain') and p not in active.values() for p, i in items):
                halted = True
            ready = sorted(((p, i) for p, i in items if i['state'] == 'ready' and p not in active.values()), key=lambda pair: pair[1]['prepared_at'])
            if not halted:
                for path, item in ready[:max(0, 2 - len(active))]:
                    print(f"dispatch {item['problem']} {item['entry']} owner={item['owner']}", flush=True)
                    active[pool.submit(execute, root, path)] = path
                    announced_idle = False
            if active:
                done, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    del active[future]
                    if not future.result():
                        halted = True  # no blind retry after a transport interruption
            elif halted:
                raise ValueError('dispatch halted: verify remote stop, then recover running/uncertain records')
            elif not watch:
                print('Ready queue empty: prepare a new decision-changing experiment.', flush=True)
                return
            else:
                if not announced_idle:
                    print('Ready queue empty; watching for independently prepared experiments.', flush=True)
                    announced_idle = True
                time.sleep(1)


def finish(root, problem, entry, analysis, decision):
    with mutex(root, 'state.lock'):
        return _finish(root, problem, entry, analysis, decision)


def _finish(root, problem, entry, analysis, decision):
    record = local(root, f'{problem}/dev/runs/{entry}/record.json')
    item = read(record)
    if item['state'] == 'done' and not git(root, 'status', '--porcelain', '--', str(record.relative_to(root))).strip():
        return  # idempotent retry after a completed commit
    if item['state'] not in ('needs_analysis', 'analyzed', 'done'):
        raise ValueError('only needs_analysis/analyzed can be finalized; recover uncertain runs first')
    for name, sha in item['hashes'].items():
        if digest(local(root, name)) != sha:
            raise ValueError('input changed after prepare; restore frozen inputs before committing the experiment')
    if decision == 'promote' and (item.get('stage') != 'candidate' or item.get('returncode') != 0 or item.get('gate_result', {}).get('status') != 'pass'):
        raise ValueError('promotion requires registered machine gates to pass; judge requirements still apply')
    log = root / problem / 'EXPERIMENTS.md'
    text = log.read_text()
    match = re.search(rf'^## {re.escape(entry)}\b.*?(?=^## |\Z)', text, re.M | re.S)
    if not match:
        raise ValueError('matching experiment section required')
    if item['state'] == 'needs_analysis':
        if '- Result: pending.' not in match[0]:
            raise ValueError('pending experiment section required')
        item.update(state='analyzed', decision=decision, analysis=analysis, analyzed_at=time.time())
        save(record, item)  # durable analysis intent precedes log finalization
    elif item['decision'] != decision or item['analysis'] != analysis:
        raise ValueError('commit retry must use the same analysis and decision')
    observed = '; '.join(f"{c['path']}={c.get('actual', 'missing')} ({c['op']} {c['value']})" for c in item.get('gate_result', {}).get('checks', []))
    result = (f"exit `{item.get('returncode', 'unknown')}`; machine gate `{item.get('gate_result', {}).get('status', 'unassessed')}`; "
              f"metrics `{json.dumps(item.get('summary', {}))}`; gates `{observed}`; wall `{item.get('wall_seconds', 0):.2f}s`, "
              f"locked `{item.get('execution', {}).get('locked_seconds', 0):.2f}s`; "
              f"raw log and gate values: `dev/runs/{entry}/`. Decision: **{decision}**.")
    section = match[0].replace('- Result: pending.', '- Result: ' + result).replace('- Analysis: pending.', '- Analysis: ' + analysis)
    if '- Result: ' + result not in section or '- Analysis: ' + analysis not in section:
        raise ValueError('finalized section differs from stored analysis intent')
    log.write_text(text[:match.start()] + section + text[match.end():])
    paths = [f'{problem}/EXPERIMENTS.md', str(record.parent.relative_to(root)), *item['inputs']]
    message = f"{problem}: {entry} {decision}\n\n{analysis}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    item['state'] = 'done'
    save(record, item)
    try:
        subprocess.run(['git', '-C', str(root), 'add', '--', *paths], check=True)
        subprocess.run(['git', '-C', str(root), 'commit', '-m', message, '--', *paths], check=True)
    except BaseException:
        item['state'] = 'analyzed'
        save(record, item)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    p = subs.add_parser('prepare'); p.add_argument('spec')
    p = subs.add_parser('dispatch'); p.add_argument('--watch', action='store_true')
    subs.add_parser('status')
    p = subs.add_parser('wait'); p.add_argument('problem', choices=PROBLEMS); p.add_argument('entry'); p.add_argument('--timeout', type=float, default=300)
    p = subs.add_parser('finish'); p.add_argument('problem', choices=PROBLEMS); p.add_argument('entry'); p.add_argument('--analysis', required=True); p.add_argument('--decision', choices=['close', 'next', 'retry', 'promote'], required=True)
    p = subs.add_parser('recover'); p.add_argument('problem', choices=PROBLEMS); p.add_argument('entry'); p.add_argument('--remote-stopped', action='store_true', required=True); p.add_argument('--reason', required=True)
    p = subs.add_parser('budget'); p.add_argument('--load-us', type=float, required=True); p.add_argument('--component-us', type=float, required=True); p.add_argument('--loads', type=int, required=True); p.add_argument('--target', type=float, default=1.02); p.add_argument('--reserve-us', type=float, default=0.)
    args = parser.parse_args(argv)
    try:
        if args.action == 'prepare':
            print(prepare(ROOT, read(Path(args.spec))))
        elif args.action == 'dispatch':
            dispatch(ROOT, args.watch)
        elif args.action == 'wait':
            if not math.isfinite(args.timeout) or args.timeout <= 0:
                raise ValueError('positive finite timeout required')
            path = local(ROOT, f'{args.problem}/dev/runs/{args.entry}/record.json')
            deadline = time.monotonic() + args.timeout
            previous = None
            while True:
                item = read(path)
                if item['state'] != previous:
                    print(f"{args.problem} {args.entry}: {item['state']} ({path.parent})", flush=True)
                    previous = item['state']
                if item['state'] in ('needs_analysis', 'analyzed', 'done', 'uncertain'):
                    return 2 if item['state'] == 'uncertain' else 0
                if time.monotonic() >= deadline:
                    print('wait timed out; job remains unchanged', file=sys.stderr)
                    return 3
                time.sleep(min(1, max(0, deadline - time.monotonic())))
        elif args.action == 'finish':
            finish(ROOT, args.problem, args.entry, args.analysis, args.decision)
        elif args.action == 'recover':
            path = local(ROOT, f'{args.problem}/dev/runs/{args.entry}/record.json')
            with mutex(ROOT, 'dispatch.lock'), mutex(ROOT, 'state.lock'):
                item = read(path)
                if item['state'] not in ('uncertain', 'running', 'preparing'):
                    raise ValueError('only uncertain/running records need recovery')
                if item['state'] == 'preparing':
                    log = ROOT / args.problem / 'EXPERIMENTS.md'
                    text = log.read_text()
                    if not re.search(rf'^## {re.escape(args.entry)}\b', text, re.M):
                        log.write_text(text.rstrip() + f"\n\n## {args.entry} — Interrupted preparation\n\n- Hypothesis: {item['hypothesis']}\n- Setting: dev/runs/{args.entry}/record.json; preparation interrupted before dispatch.\n- Result: pending.\n- Analysis: pending.\n")
                item.update(state='needs_analysis', recovery=args.reason)
                save(path, item)
        elif args.action == 'status':
            items = [read(path) for path in records(ROOT)]
            for item in items:
                lag = max(0, item.get('analyzed_at', time.time()) - item.get('finished_at', time.time())) if item['state'] in ('needs_analysis', 'analyzed', 'done') else 0
                print(f"{item['problem']} {item['entry']} {item['owner']}: {item['state']} {item.get('gate_result', {}).get('status', '')} wall={item.get('wall_seconds', 0):.1f}s locked={item.get('execution', {}).get('locked_seconds', 0):.1f}s analysis_delay={lag:.1f}s")
            completed = [i for i in items if 'wall_seconds' in i]
            if completed:
                span = max(i['finished_at'] for i in completed) - min(i['started_at'] for i in completed)
                locked = sum(i.get('execution', {}).get('locked_seconds', 0) for i in completed)
                print(f"Observed window {span:.1f}s; locked {locked:.1f}s ({100 * locked / max(span, .001):.1f}%; includes compile/check, not GPU utilization).")
            print(f"Ready: {sum(i['state'] == 'ready' for i in items)}; awaiting analysis: {sum(i['state'] == 'needs_analysis' for i in items)}. Legacy experiments: tools/workflow_context.py <problem>.")
        else:
            if not all(math.isfinite(v) for v in (args.load_us, args.component_us, args.target, args.reserve_us)) or not (0 < args.component_us <= args.load_us and args.loads > 0 and args.target > 1 and args.reserve_us >= 0):
                raise ValueError('positive finite times, component <= load, loads > 0, target > 1 and reserve >= 0 required')
            ceiling = args.component_us - args.load_us * (1 - args.target ** -args.loads)
            print(json.dumps({'assumption': 'only one of equally weighted loads changes; reserve is non-overlapping work', 'complete_ceiling_us': ceiling, 'stage_ceiling_us': ceiling - args.reserve_us, 'positive_residual': ceiling > args.reserve_us}, indent=2))
        return 0
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        print(f'flow: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
