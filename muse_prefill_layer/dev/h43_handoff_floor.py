"""H43: actual cold-route inter-layout service costs and current hybrid timeline.

No alternative GEMM is built. Layout copies are real BF16 slot<->expert-sorted
handoffs. Profile spans include contention and are diagnostics, never additive bounds.
"""
from pathlib import Path
import hashlib
import json
import statistics
import sys

import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/h100'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import Probe
from h32_repeat_audit import load


@triton.jit
def _cold_order(ORDER, OFF, COLD_ORDER, COLD_OFF, CH: tl.constexpr):
    e = tl.program_id(0)
    es = tl.arange(0, 32)
    counts = tl.load(OFF + es + 1) - tl.load(OFF + es)
    cold = tl.where(counts < 512, counts, 0)
    starts = tl.cumsum(cold, 0) - cold
    if e == 0:
        tl.store(COLD_OFF + es, starts)
        tl.store(COLD_OFF + 32, tl.sum(cold, 0))
    src = tl.load(OFF + e)
    count = tl.load(OFF + e + 1) - src
    if count < 512:
        dst = tl.sum(tl.where(es == e, starts, 0), 0)
        for begin in range(0, count, CH):
            i = begin + tl.arange(0, CH)
            value = tl.load(ORDER + src + i, i < count, other=0)
            tl.store(COLD_ORDER + dst + i, value, i < count)


@triton.jit
def _scatter(IN, OUT, ORDER, OFF, BR: tl.constexpr, BC: tl.constexpr):
    total = tl.load(OFF + 32)
    if tl.program_id(0) * BR >= total:
        return
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    slot = tl.load(ORDER + row, row < total, other=0)
    col = tl.program_id(1) * BC + tl.arange(0, BC)
    value = tl.load(IN + row[:, None].to(tl.int64) * 4096 + col[None, :], row[:, None] < total, other=0)
    tl.store(OUT + slot[:, None].to(tl.int64) * 4096 + col[None, :], value, row[:, None] < total)


def trace_summary(path):
    events = json.loads(path.read_text())['traceEvents']
    rows = [e for e in events if e.get('cat') == 'kernel' and e.get('ph') == 'X']
    if not rows:
        return {'kernels': [], 'spans': {}, 'reason': 'no CUDA graph kernel activities captured'}
    zero = min(e['ts'] for e in rows)
    kernels = [{'name': e['name'][:240], 'start_us': e['ts'] - zero, 'duration_us': e['dur'],
                'stream': e.get('args', {}).get('stream')} for e in rows]
    kernels.sort(key=lambda e: e['start_us'])
    cold = [e for e in kernels if 'gb1_n6_r2_w8' in e['name'] or 'gb2_n6_r2_w8' in e['name']]
    dq = [e for e in kernels if '_dequant_kernel' in e['name']]
    final = [e for e in kernels if '_hybrid_finalize_kernel' in e['name']]
    spans = {}
    if cold:
        spans['cold_g1_us'] = sum(e['duration_us'] for e in cold if 'gb1_' in e['name'])
        spans['cold_g2_us'] = sum(e['duration_us'] for e in cold if 'gb2_' in e['name'])
        spans['cold_span_us'] = max(e['start_us'] + e['duration_us'] for e in cold) - min(e['start_us'] for e in cold)
    if dq and final:
        begin = min(e['start_us'] for e in dq); end = min(e['start_us'] for e in final)
        hot = [e for e in kernels if begin <= e['start_us'] < end and e not in cold]
        spans['hot_span_us'] = max(e['start_us'] + e['duration_us'] for e in hot) - begin
        spans['join_start_us'] = end
    return {'kernels': kernels, 'spans': spans}


def main():
    import torch
    problem = ROOT / 'muse_prefill_layer'
    with Probe('H43', __file__) as probe:
        sys.path.insert(0, str(problem))
        prof = load(problem / 'dev/profile_non_moe.py', 'prefill_h43_profile')
        sub, ref = prof.sub, prof.reference
        sub.BENCH = False
        probe.check('candidate_hash', hashlib.sha256((problem / 'submission.py').read_bytes()).hexdigest()
                    == '237251a5bd80ed76469b0488f86b9705ef59e9521f15413f76404d8e8117a98e',
                    reason='current validated H42; no alternative GEMM implementation')
        weights = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda', router_seed=3298039462190180287)
        state = sub.prepare(weights)
        case = dict(batch=4, q_len=753, ctx=80000, layer='sliding', page=1, dist='soft', seed=1003)
        case.update(ref.case_fields(case, weights)); data = ref.generate_input(**case)
        actual = prof.materialize_case(data, state)
        x, ids, tw, start = actual['expert_norm'], actual['topk_ids'], actual['topk_weights'], data['local_start']
        tokens, cap, device = x.shape[0], x.shape[0] * 8, x.device
        order, off, slots = sub._route_prep_triton(ids, start, state['tbank'])
        cnt = torch.empty(32, dtype=torch.int32, device=device)
        lists = torch.empty(32 * tokens, dtype=torch.int32, device=device)
        hot_order = torch.empty(cap, dtype=torch.int32, device=device)
        hot_off = torch.empty(33, dtype=torch.int32, device=device)
        sub._hybrid_split_kernel[(32,)](order, off, cnt, lists, hot_order, hot_off, tokens,
                                       TAU=512, NUM_E=32, CH=1024, num_warps=4)
        cold_order = torch.empty_like(order); cold_off = torch.empty_like(off)
        inter_slot = torch.zeros((cap, 4096), dtype=torch.bfloat16, device=device)
        inter_sorted = torch.empty_like(inter_slot); roundtrip = torch.zeros_like(inter_slot)
        inv = torch.empty(cap, dtype=torch.int32, device=device)
        y = torch.empty((cap, 4096), dtype=torch.float32, device=device)
        ss = torch.zeros(cap, dtype=torch.float32, device=device)
        cu = state['cu']
        def core(mode):
            if mode == 2:
                ss.zero_()
            cu['k'].launch('gb' + str(mode) + '_n6_r2_w8', cu['sms'], 256,
                (sub._p(cu['w13q'] if mode == 1 else cu['w2q']),
                 sub._p(cu['w13s'] if mode == 1 else cu['w2s']), sub._p(cu['g13'] if mode == 1 else cu['g2']),
                 sub._p(x if mode == 1 else inter_slot), sub._p(cnt), sub._p(lists), sub._i(tokens),
                 sub._i(512 if mode == 1 else 256), sub._p(inter_slot), sub._p(y), sub._p(ss), sub._p(cu['nw1'])),
                sub._cu_smem(6))
        def metadata():
            return _cold_order[(32,)](order, off, cold_order, cold_off, 1024, num_warps=4)
        def gather():
            return sub._gather_kernel[(triton.cdiv(cap, 16), 4)](inter_slot, cold_order, cold_off, inter_sorted, inv,
                K=4096, NUM_E=32, TOPK=1, BR=16, BC=1024, num_warps=4)
        def scatter():
            return _scatter[(triton.cdiv(cap, 16), 4)](inter_sorted, roundtrip, cold_order, cold_off, 16, 1024, num_warps=4)
        with probe.phase('checking'):
            core(1); km = metadata(); kg = gather(); ks = scatter()
            cold_routes = int(cold_off[-1]); counts = (off[1:] - off[:-1]).cpu().tolist()
            selected = cold_order[:cold_routes].long()
            probe.check('gather_exact', torch.equal(inter_sorted[:cold_routes], inter_slot[selected]),
                        reason='real CU G1 BF16 values gathered into actual expert-sorted route order')
            probe.check('roundtrip_exact', torch.equal(roundtrip, inter_slot),
                        reason='scatter restores live slots byte-exactly; untouched sentinel slots stay zero')
            probe.check('nonempty', cold_routes > 0, observed=cold_routes, reason='real nonempty cold cohort')
            for name, kernel in [('metadata', km), ('gather', kg), ('scatter', ks)]:
                resources = {'registers': kernel.n_regs, 'spills': kernel.n_spills, 'shared_bytes': kernel.metadata.shared}
                probe.result['resources'][name] = resources
                probe.check(name + '_spill', kernel.n_spills == 0, observed=resources, reason='conversion does not spill')
            for mode in (1, 2):
                fn = cu['k'].fn['gb' + str(mode) + '_n6_r2_w8']
                resources = {'registers': fn.num_regs, 'local_bytes': fn.local_size_bytes,
                             'dynamic_shared_bytes': sub._cu_smem(6), 'threads': 256, 'grid': cu['sms']}
                probe.result['resources']['current_g' + str(mode)] = resources
                probe.check('current_g' + str(mode) + '_spill', fn.local_size_bytes == 0, observed=resources,
                            reason='the exact current production CUDA core has no spill')
            chunks = sum((c + 47) // 48 for c in counts if 0 < c < 512)
            probe.result['traffic'] = {'counts': counts, 'cold_routes': cold_routes, 'cold_experts': sum(0 < c < 512 for c in counts),
                'cold_48route_chunks': chunks, 'handoff_tensor_read_write_bytes': cold_routes * 4096 * 4,
                'additional_route_order_bytes': cold_routes * 4 + 33 * 4,
                'current_cold_g1_packed_request_bytes': chunks * 18 * 2**20,
                'current_cold_g2_packed_request_bytes': chunks * 9 * 2**20}
        probe.paired('copy_only_slot_to_sorted_vs_sorted_to_slot', gather, scatter, reps=64)
        def forward():
            metadata(); gather()
        def inverse():
            metadata(); scatter()
        probe.paired('metadata_plus_copy_both_directions', forward, inverse, reps=64)
        probe.paired('current_cold_g1_vs_g2_with_reset', lambda: core(1), lambda: core(2), reps=16)
        stage = lambda: sub._experts_hybrid(x, tw, ids, start, state, (6, 2, 8, 1), 512)
        probe.paired('current_parallel_hybrid_self', stage, stage, reps=8)
        graph, keep = prof.graph(stage)
        flush = torch.ones(128 << 20, dtype=torch.int32, device=device)
        flush_out = torch.empty((), dtype=torch.int64, device=device)
        traces = []
        with probe.phase('profiling'):
            for index in range(3):
                torch.sum(flush, 0, out=flush_out); torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
                    graph.replay(); torch.cuda.synchronize()
                path = Path('h100_out/h43_timeline_' + str(index) + '.json')
                trace.export_chrome_trace(str(path)); traces.append(trace_summary(path))
        probe.result['timelines'] = traces
        probe.check('timeline_available', all(t['kernels'] for t in traces), kind='diagnostic',
                    reason='trace must reveal actual branch overlap before any cross-backend core construction')
        probe.conclude('diagnostic_complete', 'Interpret conversion service and contended G1/G2 timeline; do not build or select a mixed backend from floors alone')
        del keep


if __name__ == '__main__':
    main()
