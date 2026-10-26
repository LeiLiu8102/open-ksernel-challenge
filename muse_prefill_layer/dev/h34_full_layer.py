"""H34: independent two-router full-layer confirmation of the fixed dual schedule."""
from pathlib import Path
import gc
import hashlib
import math
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/h100'))
from probe import Probe
sys.path.insert(0, str(Path(__file__).resolve().parent))
from h32_repeat_audit import load, interval


def weighted_interval(timings):
    rng = random.Random(20261026)
    draws = []
    for _ in range(4000):
        candidate = control = 0.0
        for weight, timing in timings:
            pairs = rng.choices(list(zip(timing['candidate_samples_us'], timing['control_samples_us'])), k=32)
            candidate += weight * statistics.mean(a for a, b in pairs)
            control += weight * statistics.mean(b for a, b in pairs)
        draws.append(control / candidate)
    draws.sort()
    candidate = sum(w * statistics.mean(t['candidate_samples_us']) for w, t in timings)
    control = sum(w * statistics.mean(t['control_samples_us']) for w, t in timings)
    return {'turn4_ratio': control / candidate, 'turn4_ratio_ci95': [draws[99], draws[3899]],
            'attributed_problem_ratio': (control / candidate) ** (1 / 3),
            'attributed_problem_ci95': [draws[99] ** (1 / 3), draws[3899] ** (1 / 3)],
            'weighted_candidate_us': candidate, 'weighted_control_us': control}


def main():
    import torch
    problem = ROOT / 'muse_prefill_layer'
    with Probe('H34', __file__) as probe:
        sys.path.insert(0, str(problem))
        ref = load(problem / 'reference.py', 'prefill_h33_reference')
        serial = load(problem / 'dev/versions/e04_submission.py', 'prefill_h33_serial')
        candidate = load(problem / 'dev/versions/h33_dual_stream.py', 'prefill_h33_candidate')
        serial.BENCH = candidate.BENCH = False
        probe.result['candidate_sha256'] = hashlib.sha256((problem / 'dev/versions/h33_dual_stream.py').read_bytes()).hexdigest()
        probe.result['attribution'] = 'Only tokens==3012 hybrid dispatch differs; other scored loads are identical source paths. This is changed-path attribution, not an official score.'
        keep = []
        for label, router_seed in [('fixed', None), ('selected', 3298039462190180287)]:
            with probe.phase('preparing'):
                weights = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda', router_seed=router_seed)
                state = serial.prepare(weights)
            timings = []
            risk = []
            for layer, seed, weight in [('sliding', 20261025, 46), ('full', 20261026, 16)]:
                name = label + '_' + layer
                with probe.phase('checking'):
                    case = dict(batch=4, ctx=80000, q_len=753, page=1, dist='soft', layer=layer, seed=seed)
                    case.update(ref.case_fields(case, weights))
                    data = ref.generate_input(**case)
                    a = lambda: candidate.kernel_fn(data, state)
                    b = lambda: serial.kernel_fn(data, state)
                    for side, fn in [('serial', b), ('candidate', a)]:
                        raw = ref.collect(data, fn())
                        passed, message = ref.check_implementation(data, raw, weights)
                        probe.check(name + '_' + side + '_formal', passed, observed=message,
                                    reason='complete unchanged local checker, including routing/row/cache bounds')
                        del raw
                    probe.result.setdefault('cases', {})[name] = {'case': case, 'router_seed': router_seed}
                timing = probe.paired(name, a, b, reps=32)
                probe.check(name + '_positive', timing['ratio_valid'], reason='all adjusted paired samples positive')
                ci = interval([math.log(b / a) for a, b in zip(timing['candidate_samples_us'], timing['control_samples_us'])], math.exp)
                probe.result.setdefault('shape_ci95', {})[name] = ci
                risk.append(ci[0] >= 0.995)
                timings.append((weight, timing))
                del data, a, b
                gc.collect(); torch.cuda.empty_cache()
            attribution = weighted_interval(timings)
            probe.result.setdefault('weighted_attribution', {})[label] = attribution
            positive = attribution['turn4_ratio_ci95'][0] > 1.0 and all(risk)
            probe.check(label + '_retention', positive, kind='diagnostic', observed=attribution,
                        reason='positive weighted interval and no changed shape with >0.5% lower-bound regression risk')
            keep.append(positive)
            del state, weights
            gc.collect(); torch.cuda.empty_cache()
        probe.conclude('promising' if all(keep) else 'diagnostic_complete',
                       'Preserve frozen dual-stream ingredient after independent full-layer confirmation' if all(keep)
                       else 'Preserve uncertainty; inspect weighted route-dependent behavior before composition')


if __name__ == '__main__':
    main()
