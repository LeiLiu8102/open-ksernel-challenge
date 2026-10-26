"""H37: complete weighted A/B attribution versus E04 and dual-only, two routers."""
from pathlib import Path
import gc
import hashlib
import math
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/h100'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import Probe
from h32_repeat_audit import load, interval

CASES = [
    ('turn1_sliding', 'turn 1', 46, 1, 753, 80000, 'sliding'),
    ('turn1_full', 'turn 1', 16, 1, 753, 80000, 'full'),
    ('turn4_sliding', 'turn 4', 46, 4, 753, 80000, 'sliding'),
    ('turn4_full', 'turn 4', 16, 4, 753, 80000, 'full'),
    ('first_full0', 'first turn', 16, 1, 16384, 0, 'full'),
    ('first_sliding32', 'first turn', 138, 1, 16384, 32768, 'sliding'),
    ('first_full32', 'first turn', 16, 1, 16384, 32768, 'full'),
    ('first_full64', 'first turn', 16, 1, 16384, 65536, 'full'),
]


def aggregate(records):
    import numpy as np
    rng = np.random.default_rng(20261031)
    loads = {}
    for load_name in ('turn 1', 'turn 4', 'first turn'):
        total_candidate = total_control = 0.0
        boots_candidate = np.zeros(4000)
        boots_control = np.zeros(4000)
        for name, load, weight, *_ in CASES:
            if load != load_name:
                continue
            timing = records[name]
            candidate = np.asarray(timing['candidate_samples_us'])
            control = np.asarray(timing['control_samples_us'])
            indices = rng.integers(0, len(candidate), (4000, len(candidate)))
            boots_candidate += weight * candidate[indices].mean(1)
            boots_control += weight * control[indices].mean(1)
            total_candidate += weight * candidate.mean()
            total_control += weight * control.mean()
        ratios = boots_control / boots_candidate
        loads[load_name] = {'candidate_us': float(total_candidate), 'control_us': float(total_control),
                            'ratio': float(total_control / total_candidate),
                            'ci95': np.quantile(ratios, [0.025, 0.975]).tolist(), '_bootstrap': ratios}
    overall = np.exp(np.mean([np.log(v['_bootstrap']) for v in loads.values()], axis=0))
    point = math.exp(statistics.mean(math.log(v['ratio']) for v in loads.values()))
    for value in loads.values():
        del value['_bootstrap']
    return {'loads': loads, 'problem_ratio': point,
            'problem_ci95': np.quantile(overall, [0.025, 0.975]).tolist()}


def main():
    import torch
    problem = ROOT / 'muse_prefill_layer'
    with Probe('H37', __file__) as probe:
        sys.path.insert(0, str(problem))
        ref = load(problem / 'reference.py', 'prefill_h37_ref')
        e04 = load(problem / 'dev/versions/e04_submission.py', 'prefill_h37_e04')
        dual = load(problem / 'dev/versions/h33_dual_stream.py', 'prefill_h37_dual')
        composed = load(problem / 'dev/versions/h36_dual_kv.py', 'prefill_h37_composed')
        for module in (e04, dual, composed):
            module.BENCH = False
        probe.result['candidate_sha256'] = hashlib.sha256((problem / 'dev/versions/h36_dual_kv.py').read_bytes()).hexdigest()
        total_keep, kv_keep = [], []
        for router_name, router_seed in [('fixed', None), ('selected', 3298039462190180287)]:
            with probe.phase('preparing'):
                weights = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda', router_seed=router_seed)
                state = e04.prepare(weights)
            evidence = {'e04': {}, 'dual': {}}
            for index, (name, load_name, weight, batch, length, ctx, layer) in enumerate(CASES):
                key = router_name + '_' + name
                with probe.phase('checking'):
                    case = dict(batch=batch, q_len=length, ctx=ctx, layer=layer, page=1, dist='soft', seed=20261050 + index)
                    case.update(ref.case_fields(case, weights))
                    data = ref.generate_input(**case)
                    candidate_fn = lambda: composed.kernel_fn(data, state)
                    e04_fn = lambda: e04.kernel_fn(data, state)
                    dual_fn = lambda: dual.kernel_fn(data, state)
                    for side, fn in [('e04', e04_fn), ('composed', candidate_fn)]:
                        raw = ref.collect(data, fn())
                        passed, message = ref.check_implementation(data, raw, weights)
                        probe.check(key + '_' + side + '_formal', passed, observed=message,
                                    reason='unchanged formal full-layer checker on independent fresh inputs')
                        del raw
                    probe.result.setdefault('cases', {})[key] = {'case': case, 'router_seed': router_seed, 'weight': weight}
                for control_name, control_fn, reps in [('e04', e04_fn, 32), ('dual', dual_fn, 64)]:
                    timing = probe.paired(key + '_vs_' + control_name, candidate_fn, control_fn, reps=reps)
                    probe.check(key + '_' + control_name + '_positive', timing['ratio_valid'], reason='all adjusted samples positive')
                    evidence[control_name][name] = timing
                del data, candidate_fn, e04_fn, dual_fn
                gc.collect(); torch.cuda.empty_cache()
            for control_name in ('e04', 'dual'):
                attribution = aggregate(evidence[control_name])
                probe.result.setdefault('weighted_ab', {})[router_name + '_vs_' + control_name] = attribution
                credible = attribution['problem_ci95'][0] > 1.0
                risk = all(v['ci95'][0] >= 0.995 for v in attribution['loads'].values())
                probe.check(router_name + '_' + control_name + '_retention', credible and risk,
                            kind='diagnostic', observed=attribution,
                            reason='positive complete weighted interval with <=0.5% load-level regression risk')
                (total_keep if control_name == 'e04' else kv_keep).append(credible and risk)
            del state, weights
            gc.collect(); torch.cuda.empty_cache()
        probe.result['total_preserved'] = all(total_keep)
        probe.result['kv_increment_preserved'] = all(kv_keep)
        probe.conclude('promising' if all(total_keep) else 'diagnostic_complete',
            'Complete composition gain retained; classify KV increment independently by its interval' if all(total_keep)
            else 'Complete A/B uncertainty remains provisional; no arbitrary minimum-gain rejection')


if __name__ == '__main__':
    main()
