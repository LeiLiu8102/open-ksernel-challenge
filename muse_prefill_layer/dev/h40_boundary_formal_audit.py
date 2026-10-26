"""H40: fixed existing Triton boundary implementation versus default JIT on H100."""
from pathlib import Path
import gc
import hashlib
import importlib
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/h100'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import Probe
from h32_repeat_audit import load, interval


def main():
    import torch
    problem = ROOT / 'muse_prefill_layer'
    with Probe('H40', __file__) as probe:
        sys.path.insert(0, str(problem))
        profile = load(problem / 'dev/profile_non_moe.py', 'prefill_h40_profile')
        impl = importlib.import_module('sglang.kernels.ops.muse_spark_v12.fused_norm_residual')
        ref, sub = profile.reference, profile.sub
        sub.BENCH = False
        probe.check('candidate_hash', hashlib.sha256((problem / 'submission.py').read_bytes()).hexdigest()
                    == 'fa9a455dddb8d6950d016a96754da331ec7d24ad62272f4110767c1052917302',
                    reason='materialize actual retained H36/H37 candidate path')
        weights = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
        state = sub.prepare(weights)
        retained = []
        for index, tokens in enumerate((753, 3012, 16384)):
            with probe.phase('preparing'):
                case = dict(profile.CASES[tokens], seed=20261060 + index)
                case.update(ref.case_fields(case, weights))
                data = ref.generate_input(**case)
                actual = profile.materialize_case(data, state)
            for boundary, stream, branch in [('attn_boundary', data['stream'], actual['attn_output']),
                                              ('ffn_boundary', actual['stream'], actual['ffn_output'])]:
                name = boundary + '_' + str(tokens)
                op = state[boundary]
                with probe.phase('checking'):
                    probe.check(name + '_default_jit', op.jit_selected(),
                                reason='the production control really selects the JIT backend claimed by this hypothesis')
                    expected = op.forward_native(stream, branch, branch_dtype=torch.bfloat16)
                    candidate = lambda: op.forward_triton(stream, branch, branch_dtype=torch.bfloat16)
                    control = lambda: op(stream, branch, branch_dtype=torch.bfloat16)
                    a, b = candidate(), control()
                    measures = {}
                    for side, outputs in [('triton', a), ('jit', b)]:
                        for output_index, tolerance in [(0, 5e-3), (1, 1e-5)]:
                            passed, message = ref.compare(outputs[output_index], expected[output_index], tolerance)
                            probe.check(name + '_' + side + '_' + str(output_index), passed, kind='diagnostic', observed=message,
                                        reason='native rounding and row comparison is diagnostic; unchanged formal layer checker decides validity')
                        measures[side + '_hidden_rel'] = sub._rel(outputs[0], expected[0])
                        measures[side + '_stream_rel'] = sub._rel(outputs[1], expected[1])
                    measures['cross_hidden_bitwise'] = bool(torch.equal(a[0], b[0]))
                    measures['cross_stream_bitwise'] = bool(torch.equal(a[1], b[1]))
                    probe.result.setdefault('accuracy', {})[name] = measures
                    # Preserve native deviations as diagnostics; actual problem bounds
                    # decide validity on both full-layer implementations symmetrically.
                    raw = ref.collect(data, sub.kernel_fn(data, state))
                    passed, message = ref.check_implementation(data, raw, weights)
                    probe.check(name + '_jit_formal', passed, observed=message,
                                reason='complete unchanged formal checker for current JIT path')
                    del raw
                    state[boundary] = op.forward_triton
                    try:
                        raw = ref.collect(data, sub.kernel_fn(data, state))
                    finally:
                        state[boundary] = op
                    passed, message = ref.check_implementation(data, raw, weights)
                    probe.check(name + '_triton_formal', passed, observed=message,
                                reason='complete unchanged formal checker with only this boundary backend changed')
                    del raw
                    cache = impl._fused_norm_residual_triton_kernel.device_caches[torch.cuda.current_device()][0]
                    resources = [{'registers': int(k.n_regs), 'spills': int(k.n_spills),
                                  'shared_bytes': int(k.metadata.shared), 'num_warps': int(k.metadata.num_warps)}
                                 for k in cache.values()]
                    probe.result['resources'][name] = resources
                    probe.check(name + '_spill', bool(resources) and all(k['spills'] == 0 for k in resources),
                                observed=resources, reason='actual compiled Triton backend has no local-memory spill')
                    cfg = impl._fused_norm_residual_config(8192, 1 if tokens <= 2048 else 2, tokens,
                                                         op._post_norm_is_input_scale)
                    probe.result.setdefault('launch_config', {})[name] = list(cfg)
                timing = probe.paired(name, candidate, control, reps=64)
                probe.check(name + '_net_positive', timing['ratio_valid'], reason='all adjusted paired samples positive')
                ci = interval([math.log(b / a) for a, b in zip(timing['candidate_samples_us'], timing['control_samples_us'])], math.exp)
                probe.result.setdefault('speedup_ci95', {})[name] = ci
                positive = ci[0] > 1.0
                probe.check(name + '_retention', positive, kind='diagnostic', observed=ci,
                            reason='credible small backend benefit, no fixed percentage minimum')
                if positive:
                    retained.append(name)
                del a, b, expected, candidate, control
            del data, actual
            gc.collect(); torch.cuda.empty_cache()
        probe.result['retained_keys'] = retained
        probe.conclude('promising' if retained else 'diagnostic_complete',
                       'Propose fixed shape-key backend composition for independently positive keys only' if retained
                       else 'No credible fixed-backend gain; preserve measured uncertainty without a geometry sweep')


if __name__ == '__main__':
    main()
