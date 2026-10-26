"""H41: independent full-layer confirmation of the three fixed boundary keys."""
from pathlib import Path
import gc
import hashlib
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/h100'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import Probe
from h32_repeat_audit import load

CASES = [('turn1_sliding', 'turn 1', 46, 1, 'sliding'), ('turn1_full', 'turn 1', 16, 1, 'full'),
         ('turn4_sliding', 'turn 4', 46, 4, 'sliding'), ('turn4_full', 'turn 4', 16, 4, 'full')]


def attribution(records):
    import numpy as np
    rng = np.random.default_rng(20261071)
    loads = {}
    for label in ('turn 1', 'turn 4'):
        a = b = 0.0
        ac, bc = np.zeros(4000), np.zeros(4000)
        for name, load, weight, *_ in CASES:
            if load != label:
                continue
            rec = records[name]
            candidate = np.asarray(rec['candidate_samples_us']); control = np.asarray(rec['control_samples_us'])
            idx = rng.integers(0, len(candidate), (4000, len(candidate)))
            ac += weight * candidate[idx].mean(1); bc += weight * control[idx].mean(1)
            a += weight * candidate.mean(); b += weight * control.mean()
        boots = bc / ac
        loads[label] = {'ratio': float(b / a), 'candidate_us': float(a), 'control_us': float(b),
                        'ci95': np.quantile(boots, [0.025, 0.975]).tolist(), '_boots': boots}
    boots = np.exp(sum(np.log(v['_boots']) for v in loads.values()) / 3)
    point = math.exp(sum(math.log(v['ratio']) for v in loads.values()) / 3)
    for value in loads.values():
        del value['_boots']
    return {'loads': loads, 'attributed_problem_ratio': point,
            'attributed_problem_ci95': np.quantile(boots, [0.025, 0.975]).tolist(),
            'unchanged_first_turn_ratio': 1.0}


def main():
    import torch
    problem = ROOT / 'muse_prefill_layer'
    with Probe('H41', __file__) as probe:
        sys.path.insert(0, str(problem))
        ref = load(problem / 'reference.py', 'prefill_h41_ref')
        baseline = load(problem / 'dev/versions/h36_dual_kv.py', 'prefill_h41_baseline')
        candidate = load(problem / 'dev/versions/h41_boundary_keys.py', 'prefill_h41_candidate')
        baseline.BENCH = candidate.BENCH = False
        probe.result['candidate_sha256'] = hashlib.sha256((problem / 'dev/versions/h41_boundary_keys.py').read_bytes()).hexdigest()
        retained = []
        for label, router_seed in [('fixed', None), ('selected', 3298039462190180287)]:
            with probe.phase('preparing'):
                weights = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda', router_seed=router_seed)
                state = baseline.prepare(weights)
                candidate_state = candidate._select_boundary_backends(dict(state))
            records = {}
            for index, (name, load_name, weight, batch, layer) in enumerate(CASES):
                key = label + '_' + name
                with probe.phase('checking'):
                    case = dict(batch=batch, ctx=80000, q_len=753, layer=layer, page=1, dist='soft', seed=20261070 + index)
                    case.update(ref.case_fields(case, weights)); data = ref.generate_input(**case)
                    a = lambda: candidate.kernel_fn(data, candidate_state)
                    b = lambda: baseline.kernel_fn(data, state)
                    output_b = b(); ids_b = output_b[2].clone()
                    raw = ref.collect(data, output_b)
                    passed, message = ref.check_implementation(data, raw, weights)
                    probe.check(key + '_baseline_formal', passed, observed=message, reason='unchanged full formal checker')
                    del raw, output_b
                    output_a = a(); raw = ref.collect(data, output_a)
                    passed, message = ref.check_implementation(data, raw, weights)
                    probe.check(key + '_candidate_formal', passed, observed=message,
                                reason='actual changed boundary, complete routing/residual/hidden/cache bounds')
                    probe.result.setdefault('routing_diagnostics', {})[key] = {
                        'different_id_entries': int((ids_b != output_a[2]).sum()), 'local_start': int(data['local_start'])}
                    probe.result.setdefault('cases', {})[key] = {'case': case, 'router_seed': router_seed, 'weight': weight}
                    del output_a, ids_b, raw
                timing = probe.paired(key, a, b, reps=128)
                probe.check(key + '_net_positive', timing['ratio_valid'], reason='all adjusted paired samples positive')
                records[name] = timing
                del data, a, b
                gc.collect(); torch.cuda.empty_cache()
            result = attribution(records)
            probe.result.setdefault('weighted_attribution', {})[label] = result
            keep = result['attributed_problem_ci95'][0] > 1.0 and all(v['ci95'][0] >= 0.995 for v in result['loads'].values())
            probe.check(label + '_retention', keep, kind='diagnostic', observed=result,
                        reason='positive complete changed-path interval, unchanged first-turn source, <=0.5% per-load regression risk')
            retained.append(keep)
            del state, candidate_state, weights
            gc.collect(); torch.cuda.empty_cache()
        probe.conclude('promising' if all(retained) else 'diagnostic_complete',
                       'Fixed boundary keys warrant normal full-test/scored validation before adoption' if all(retained)
                       else 'Preserve positive unresolved effects provisionally; do not claim a universal backend gain')


if __name__ == '__main__':
    main()
