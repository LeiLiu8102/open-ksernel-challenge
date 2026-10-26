"""H32: audit H31's raw-repeat gate and preserve credible small scheduling gains."""
from pathlib import Path
import gc
import hashlib
import importlib.util
import math
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/h100'))
from probe import Probe


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def interval(values, transform=lambda x: x):
    rng = random.Random(20261025)
    samples = sorted(transform(statistics.mean(rng.choices(values, k=len(values)))) for _ in range(4000))
    return [samples[99], samples[3899]]


def main():
    import torch
    old = load(ROOT / 'muse_prefill_layer/dev/h31_dual_stream_hybrid.py', 'prefill_h32_h31')
    sub, ref = old.sub, old.reference
    with Probe('H32', __file__) as probe:
        probe.check('incumbent_hash', hashlib.sha256((old.PROBLEM / 'submission.py').read_bytes()).hexdigest()
                    == 'c4990b99d59aa1c1180a3b1aac3cd60c212df82d12d986d9f4c7a132d75bcb35',
                    reason='exact E04 incumbent and unchanged H31 scheduling helper')
        overall = []
        for label, router_seed in [('fixed', None), ('h31_selected', 3298039462190180287)]:
            with probe.phase('preparing'):
                weights = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda', router_seed=router_seed)
                state = sub.prepare(weights)
                probe.check(label + '_cuda', state['cu'] is not None, reason='production CUDA branch available')
                case = dict(old.CASES[2])
                case.update(ref.case_fields(case, weights))
                data = ref.generate_input(**case)
                front = ref.ref_front(data, weights)
                ids = front['biased'].topk(ref.TOP_K, dim=-1).indices.to(torch.int32).contiguous()
                picked = front['scores'].gather(1, ids.long())
                tw = (picked / (picked.sum(-1, keepdim=True) + ref.ROUTE_EPS) * ref.ROUTE_SCALE).contiguous()
                start = data['local_start']
                x = state['pre_expert_norm'](sub._gemm(front['h'].to(torch.bfloat16), state['dense']['pooler'])).contiguous()
                local_ids = ((ids - start) % ref.N_EXPERTS).to(torch.int32)
                local = local_ids < ref.LOCAL_EXPERTS
                counts = torch.bincount(local_ids[local].long(), minlength=ref.LOCAL_EXPERTS).cpu().tolist()
                probe.result.setdefault('routing', {})[label] = {'router_seed': router_seed, 'case': case,
                    'counts': counts, 'traffic': old.traffic_model(counts, state)}
                serial = lambda: sub._experts_hybrid(x, tw, ids, start, state, old.SPEC, old.TAU)
                dual = lambda: old.dual_stream_hybrid(x, tw, ids, start, state)
            with probe.phase('checking'):
                serials = [serial() for _ in range(3)]
                duals = [dual() for _ in range(3)]
                torch.cuda.synchronize()
                toks = torch.arange(0, x.shape[0], max(1, x.shape[0] // 24), device='cuda')[:24]
                expected = sub._ref_tokens(x, local_ids, tw, weights, state['post_expert_w'], toks)
                measures = {'serial_bitwise_repeat': all(torch.equal(serials[0], o) for o in serials[1:]),
                            'dual_bitwise_repeat': all(torch.equal(duals[0], o) for o in duals[1:]),
                            'serial_self_rel': max(sub._rel(o, serials[0]) for o in serials[1:]),
                            'dual_self_rel': max(sub._rel(o, duals[0]) for o in duals[1:]),
                            'cross_rel': max(sub._rel(o, serials[0]) for o in duals)}
                for side, outputs in [('serial', serials), ('dual', duals)]:
                    errors = [sub._rel(o[toks], expected) for o in outputs]
                    measures[side + '_reference_rel'] = errors
                    probe.check(label + '_' + side + '_finite', all(bool(torch.isfinite(o).all()) for o in outputs),
                                reason='every full stage output finite')
                    probe.check(label + '_' + side + '_reference', max(errors) <= 1e-2,
                                observed=errors, reason='24 sampled tokens against the same FP32 MoE reference, <=1%')
                probe.result.setdefault('repeat_audit', {})[label] = measures
                # The stage audit alone is not layer correctness evidence. Run the
                # actual whole layer on both schedules through the official local checker.
                original_hybrid = sub._experts_hybrid
                def full_dual():
                    sub._experts_hybrid = lambda a, b, c, d, e, spec, tau: old.dual_stream_hybrid(a, b, c, d, e)
                    try:
                        return sub.kernel_fn(data, state)
                    finally:
                        sub._experts_hybrid = original_hybrid
                for side, fn in [('serial', lambda: sub.kernel_fn(data, state)), ('dual', full_dual)]:
                    raw = ref.collect(data, fn())
                    passed, message = ref.check_implementation(data, raw, weights)
                    probe.check(label + '_' + side + '_formal_layer', passed,
                                observed=message, reason='unchanged local formal checker including routing, row bounds and KV cache')
                    del raw
                for name in ('gb1_n6_r2_w8', 'gb2_n6_r2_w8'):
                    fn = state['cu']['k'].fn[name]
                    probe.result['resources'][label + '_' + name] = old.kernel_attrs(fn)
                    probe.check(label + '_' + name + '_spill', fn.local_size_bytes == 0,
                                observed=fn.local_size_bytes, reason='unchanged production CUDA branch does not spill')
            timing = probe.paired(label, dual, serial, reps=32)
            probe.check(label + '_net_positive', timing['ratio_valid'], reason='all overhead-adjusted samples positive')
            logs = [math.log(b / a) for a, b in zip(timing['candidate_samples_us'], timing['control_samples_us'])]
            ci = interval(logs, math.exp)
            saving_ci = interval([-v for v in timing['delta_samples_us']])
            credible = ci[0] > 1.0 and saving_ci[0] > 0.0
            probe.result.setdefault('confidence', {})[label] = {'geomean_speedup_ci95': ci,
                'mean_saving_ci95_us': saving_ci, 'credible_positive': credible}
            probe.check(label + '_preservation', credible, kind='diagnostic', observed=ci,
                        reason='preserve only a positive 95% paired bootstrap interval under both route proxies')
            overall.append(credible)
            del serials, duals, expected, x, front, data, state, weights, serial, dual, full_dual, original_hybrid
            gc.collect(); torch.cuda.empty_cache()
        probe.conclude('promising' if all(overall) else 'diagnostic_complete',
                       'Both routing proxies preserve a small scheduling win; propose full-layer validation' if all(overall)
                       else 'Record the repeat-gate audit; no two-proxy preservation decision yet')


if __name__ == '__main__':
    main()
