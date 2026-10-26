"""H35: fuse unscaled BF16 K/V conversion directly into the paged FP8 cache."""
from pathlib import Path
import gc
import math
import sys

import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/h100'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import Probe
from h32_repeat_audit import load, interval


@triton.jit
def _store_kernel(K, V, KC, VC, LOC, T: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
                  B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row, col = i // 128, i % 128
    valid = row < T
    loc = tl.load(LOC + row, valid, other=-1)
    k = tl.load(K + row * KS + col, valid, other=0)
    v = tl.load(V + row * VS + col, valid, other=0)
    # Cast to the exact cache dtype; slot 0 is live, only negative locations skip.
    tl.store(KC + loc * 128 + col, k.to(KC.dtype.element_ty), valid & (loc >= 0))
    tl.store(VC + loc * 128 + col, v.to(VC.dtype.element_ty), valid & (loc >= 0))


def fused_store(k, v, k_cache, v_cache, locations):
    assert k.shape[1] == v.shape[1] == 128 and k.stride(1) == v.stride(1) == 1
    return _store_kernel[(triton.cdiv(k.numel(), 512),)](
        k, v, k_cache, v_cache, locations, k.shape[0], k.stride(0), v.stride(0), 512, num_warps=4)


def main():
    import torch
    problem = ROOT / 'muse_prefill_layer'
    with Probe('H35', __file__) as probe:
        sys.path.insert(0, str(problem))
        ref = load(problem / 'reference.py', 'prefill_h35_ref')
        sub = load(problem / 'dev/versions/e04_submission.py', 'prefill_h35_sub')
        sub.BENCH = False
        weights = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
        state = sub.prepare(weights)
        all_positive = []
        cases = [('t753', 1, 753, 80000, 'sliding', 1, 'soft'),
                 ('t3012', 4, 753, 80000, 'sliding', 1, 'soft'),
                 ('t16384', 1, 16384, 32768, 'sliding', 1, 'soft'),
                 ('page64', 3, 200, 5000, 'full', 64, 'outliers')]
        for index, (name, batch, length, ctx, layer, page, dist) in enumerate(cases):
            with probe.phase('checking'):
                case = dict(batch=batch, q_len=length, ctx=ctx, layer=layer, page=page, dist=dist,
                            seed=20261027 + index, kv_scale=1.0)
                data = ref.generate_input(**case)
                cfg = data['config']; tokens = cfg['tokens']
                qkv = sub._gemm(data['attn_input'], state['dense']['qkv_gate'])
                if cfg['rope_theta']:
                    _, k = state['qk_norm'](qkv, data['positions'], state['cos_sin'])
                else:
                    _, k = state['qk_norm'](qkv)
                k = k.reshape(tokens, 128)
                v = qkv[:, 1152:1280]
                kc, vc = data['k_cache'].clone(), data['v_cache'].clone()
                def candidate():
                    return fused_store(k, v, kc, vc, data['cache_loc'])
                def control():
                    return sub.store_cache(k.to(sub.FP8).view(torch.uint8), v.to(sub.FP8).view(torch.uint8),
                        data['k_cache'].view(-1, 128).view(torch.uint8),
                        data['v_cache'].view(-1, 128).view(torch.uint8), data['cache_loc'], reserved_skip_index=-1)
                compiled = candidate(); control()
                probe.check(name + '_exact_cache', torch.equal(kc.view(torch.uint8), data['k_cache'].view(torch.uint8))
                            and torch.equal(vc.view(torch.uint8), data['v_cache'].view(torch.uint8)),
                            reason='all cache bytes including untouched rows match current cast+scatter')
                first_k, first_v = kc.clone(), vc.clone(); candidate()
                probe.check(name + '_repeat', torch.equal(kc.view(torch.uint8), first_k.view(torch.uint8))
                            and torch.equal(vc.view(torch.uint8), first_v.view(torch.uint8)), reason='cache bytes repeat exactly')
                resources = {'registers': compiled.n_regs, 'spill_count': compiled.n_spills,
                             'shared_bytes': compiled.metadata.shared, 'threads': 128,
                             'grid': triton.cdiv(k.numel(), 512)}
                probe.result['resources'][name] = resources
                probe.check(name + '_spill', compiled.n_spills == 0, observed=resources,
                            reason='ordinary launch succeeds and fused kernel introduces no local-memory spill')
                probe.result.setdefault('cases', {})[name] = {'case': case, 'k_stride': list(k.stride()),
                    'v_stride': list(v.stride()), 'minimum_read_write_bytes': tokens * 128 * 6}
            timing = probe.paired(name, candidate, control, reps=64)
            probe.check(name + '_positive_net', timing['ratio_valid'], reason='all adjusted paired samples positive')
            ci = interval([math.log(b / a) for a, b in zip(timing['candidate_samples_us'], timing['control_samples_us'])], math.exp)
            probe.result.setdefault('speedup_ci95', {})[name] = ci
            if name != 'page64':
                all_positive.append(ci[0] > 1.0)
                probe.check(name + '_retention', ci[0] > 1.0, kind='diagnostic', observed=ci,
                            reason='retain credible small benefit without a fixed percentage minimum')
            del data, qkv, k, v, kc, vc, first_k, first_v, candidate, control
            gc.collect(); torch.cuda.empty_cache()
        probe.conclude('promising' if all(all_positive) else 'diagnostic_complete',
                       'Propose composition with retained dual-stream schedule and full-layer validation' if all(all_positive)
                       else 'Keep uncertain results provisional; no full-layer adoption from the stage alone')


if __name__ == '__main__':
    main()
