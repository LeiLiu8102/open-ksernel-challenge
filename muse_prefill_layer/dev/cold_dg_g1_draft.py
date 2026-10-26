"""Unrun offline draft: cold-cohort DG-G1 service with dequant and handoff.

No H experiment is registered and no GPU execution or timing has occurred.
Review inputs, reference mapping and gates before preregistering a future run.
"""
from pathlib import Path
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/h100'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import Probe
from h32_repeat_audit import load
from h43_handoff_floor import _cold_order, _scatter


def main():
    import torch
    import torch.nn.functional as F
    import triton
    problem = ROOT / 'muse_prefill_layer'
    with Probe('UNRUN_COLD_G1_DRAFT', __file__) as probe:
        sys.path.insert(0, str(problem))
        prof = load(problem / 'dev/profile_non_moe.py', 'prefill_cold_g1_draft_profile')
        sub, ref = prof.sub, prof.reference
        from nvfp4 import dequantize
        sub.BENCH = False
        probe.check('current_hash', hashlib.sha256((problem / 'submission.py').read_bytes()).hexdigest()
                    == '237251a5bd80ed76469b0488f86b9705ef59e9521f15413f76404d8e8117a98e',
                    reason='current fully validated H42 source')
        weights = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda', router_seed=3298039462190180287)
        state = sub.prepare(weights)
        case = dict(batch=4, ctx=80000, q_len=753, layer='sliding', page=1, dist='soft', seed=1003)
        case.update(ref.case_fields(case, weights)); data = ref.generate_input(**case)
        actual = prof.materialize_case(data, state)
        x, ids, start = actual['expert_norm'], actual['topk_ids'], data['local_start']
        tokens, cap, dev = x.shape[0], x.shape[0] * 8, x.device
        order, off, slots = sub._route_prep_triton(ids, start, state['tbank'])
        cnt = torch.empty(32, dtype=torch.int32, device=dev); lists = torch.empty(32 * tokens, dtype=torch.int32, device=dev)
        hot_order = torch.empty(cap, dtype=torch.int32, device=dev); hot_off = torch.empty(33, dtype=torch.int32, device=dev)
        sub._hybrid_split_kernel[(32,)](order, off, cnt, lists, hot_order, hot_off, tokens,
                                       TAU=512, NUM_E=32, CH=1024, num_warps=4)
        cold_order = torch.empty_like(order); cold_off = torch.empty_like(off)
        inter_cu = torch.zeros((cap, 4096), dtype=torch.bfloat16, device=dev)
        inter_dg = torch.zeros_like(inter_cu)
        inv = torch.empty(cap, dtype=torch.int32, device=dev)
        # MODE1 does not write these MODE2 outputs; preserve their production dtypes.
        dummy_y = torch.empty((cap, 4096), dtype=torch.float32, device=dev)
        dummy_ss = torch.empty(cap, dtype=torch.float32, device=dev)
        cu, tb = state['cu'], state['tbank']
        def cuda_g1():
            cu['k'].launch('gb1_n6_r2_w8', cu['sms'], 256,
                (sub._p(cu['w13q']), sub._p(cu['w13s']), sub._p(cu['g13']), sub._p(x),
                 sub._p(cnt), sub._p(lists), sub._i(tokens), sub._i(512), sub._p(inter_cu),
                 sub._p(dummy_y), sub._p(dummy_ss), sub._p(cu['nw1'])), sub._cu_smem(6))
        def dg_g1():
            km = _cold_order[(32,)](order, off, cold_order, cold_off, 1024, num_warps=4)
            # Never cache BF16 dequant weights: the entire selected bank is rebuilt in the timed call.
            w13 = torch.empty((32, 8192, 4096), dtype=torch.bfloat16, device=dev)
            kd = sub._dequant_kernel[(32 * 8192 // sub.DQ_ROWS, 4)](
                tb['w13_v4'].view(torch.int32), tb['w13_sf'], w13, cold_off,
                K=4096, BN=16, KB=1024, RB=sub.DQ_ROWS, ROWS_PER_E=8192, SKIP=True, EMU=sub.EMU, num_warps=8)
            gathered = torch.empty((cap, 4096), dtype=torch.bfloat16, device=dev)
            kg = sub._gather_kernel[(triton.cdiv(cap, 16), 4)](x, cold_order, cold_off, gathered, inv,
                K=4096, NUM_E=32, TOPK=8, BR=16, BC=1024, num_warps=4)
            hidden = torch._grouped_mm(gathered, w13.transpose(1, 2), offs=cold_off[1:])
            sorted_inter = torch.empty_like(gathered)
            ka = sub._silu_kernel[(triton.cdiv(cap, 8), 8)](hidden, tb['w13_gs'], cold_off, sorted_inter,
                N=4096, NUM_E=32, BR=8, BC=512, num_warps=4)
            ks = _scatter[(triton.cdiv(cap, 16), 4)](sorted_inter, inter_dg, cold_order, cold_off, 16, 1024, num_warps=4)
            return sorted_inter, (km, kd, kg, ka, ks)
        with probe.phase('checking'):
            cuda_g1(); sorted_inter, kernels = dg_g1()
            offsets = cold_off.cpu().tolist(); counts = (off[1:] - off[:-1]).cpu().tolist()
            routes = offsets[-1]; live_slots = cold_order[:routes].long()
            positions = [offsets[e] for e in range(32) if offsets[e + 1] > offsets[e]]
            positions += [int(i * (routes - 1) / 10) for i in range(11)]
            positions = list(dict.fromkeys(positions))
            sample_positions = torch.tensor(positions, dtype=torch.long, device=dev)
            sample_slots = cold_order[sample_positions].long()
            sample_experts = slots.flatten()[sample_slots].long()
            expected = torch.empty((len(positions), 4096), dtype=torch.bfloat16, device=dev)
            for expert in range(32):
                mask = sample_experts == expert
                if bool(mask.any()):
                    h = x[(sample_slots[mask] // 8)].float() @ dequantize(
                        weights['w13'][expert], weights['w13_sf'][expert], weights['w13_gs'][expert]).T
                    expected[mask] = (F.silu(h[:, :4096]) * h[:, 4096:]).to(torch.bfloat16)
            for name, output in [('cu', inter_cu), ('dg', inter_dg)]:
                probe.check(name + '_finite', bool(torch.isfinite(output[live_slots]).all()), reason='all live G1 outputs finite')
                passed, message = ref.compare(output[sample_slots], expected, 1e-2)
                probe.check(name + '_fp32_reference', passed, observed=message,
                            reason='sample every nonempty expert plus uniform live routes against FP32 NVFP4+SiLU reference')
            probe.check('scatter_exact', torch.equal(inter_dg[live_slots], sorted_inter[:routes]),
                        reason='DG SiLU outputs map back to token slots byte-exactly')
            for name, kernel in zip(('metadata', 'dequant_w13', 'gather', 'silu', 'scatter'), kernels):
                resource = {'registers': kernel.n_regs, 'spills': kernel.n_spills, 'shared_bytes': kernel.metadata.shared}
                probe.result['resources'][name] = resource
                probe.check(name + '_spill', kernel.n_spills == 0, observed=resource, reason='all explicit DG-G1 helper kernels spill-free')
            probe.result['setting'] = {'case': case, 'counts': counts, 'cold_routes': routes,
                'cold_experts': sum(0 < c < 512 for c in counts), 'sampled_slots': len(positions),
                'cu_vs_dg_inter_rel': sub._rel(inter_cu[live_slots], inter_dg[live_slots])}
        timing = probe.paired('complete_cold_dg_g1_vs_cu_g1', dg_g1, cuda_g1, reps=32)
        probe.check('positive_net', timing['ratio_valid'], reason='all adjusted timing samples positive')
        extra = timing['candidate_us'] - timing['control_us']
        probe.result['economic_screen'] = {'isolated_extra_us': extra,
            'h43_observed_hot_wait_range_us': [330.0, 475.0],
            'not_a_mathematical_bound': True,
            'complete_parallel_followup_plausible': extra < 475.0}
        probe.conclude('promising' if extra < 475.0 else 'diagnostic_complete',
                       'One fixed full DG-G1->CU-G2 branch comparison may repay exposed hot waiting; preserve overlap uncertainty' if extra < 475.0
                       else 'Full-cohort isolated overhead exceeds observed exposed waiting; defer this fixed all-cold topology')


if __name__ == '__main__':
    main()
