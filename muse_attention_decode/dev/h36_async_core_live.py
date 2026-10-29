"""H36: first live GPU admission of the H35 fixed wait0-versus-wait1 cached core.

Mechanical retry only: changes experiment label/output path versus
dev/h35_async_core_probe.py. Reuses the byte-identical, unchanged
h35_async_attention_core.py kernel source and the identical schedule,
inputs, seeds and gates H35 preregistered offline. No algorithm change.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/h100"))
sys.path.insert(0, str(HERE))


def schedule_check(count):
    """Model committed matrix groups, output access and raw slot ownership."""
    pending = [("Q", 0)]
    raw_owners = {i: i for i in range(3)}
    def wait(n):
        while len(pending) > n:
            pending.pop(0)
    for i in range(count):
        wait(0 if i == 0 else 1)
        assert ("Q", i) not in pending
        assert raw_owners[i % 3] == i
        if i + 1 < count:
            assert raw_owners[(i + 1) % 3] == i + 1
            pending.append(("Q", i + 1))
        wait(1 if i + 1 < count else 0)
        assert not any(kind == "P" for kind, _ in pending)
        pending.append(("P", i))
        assert not any(kind == "Q" and tile % 3 == i % 3 for kind, tile in pending)
        raw_owners[i % 3] = i + 3
    wait(0)
    assert not pending


def cpu_check():
    core = HERE / "h35_async_attention_core.py"
    ast.parse(core.read_text())
    for count in (1, 2, 3, 4, 8, 155, 157):
        schedule_check(count)
    text = core.read_text()
    assert 'deps=(out_token, p_previous)' in text
    assert '[3, 32, 64]' in text and '[2, 32, 64]' in text
    assert 'num_warps' not in text and 'range(count)' in text
    print("H36 CPU source/schedule checks passed (unchanged H35 core); compiler/register allocation not validated")


def main(reps):
    import cupy as cp
    import torch
    import triton
    from bench import Timer, _load
    from probe import Probe
    from h26_production_fp8_probe import codegen, ratio_interval
    from h35_async_attention_core import partial_core
    sys.path.insert(0, str(HERE.parent))
    import reference
    torch.backends.cuda.matmul.allow_tf32 = False
    with Probe("H36", __file__) as probe:
        probe.result["core_source_sha256"] = hashlib.sha256((HERE / "h35_async_attention_core.py").read_bytes()).hexdigest()
        probe.result["stack"] = {"torch": torch.__version__, "triton": triton.__version__,
            "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0)}
        production = _load(HERE / "versions/h29_fp8_verify_sliding.py", "h36_production")
        timer = Timer(reps)
        records = []
        for seed in (20261108, 20261109):
            data = reference.generate_input(batch=16, ctx=80000, heads="tp8", layer="full",
                page=1, q_len=8, spread="agentic", dist="coherent", seed=seed)
            qin = data["qkv"][..., :1024].reshape(16, 8, 2, 8, 64).float()
            qin = qin.permute(0, 2, 1, 3, 4).reshape(16, 2, 64, 64)
            q = (qin * torch.rsqrt(qin.square().mean(-1, keepdim=True) + 1e-5)).to(torch.float8_e4m3fn).contiguous()
            qs = data["config"]["qk_scale_factor"] * data["config"]["sm_scale"] * float(data["k_scale"]) * math.log2(math.e)
            outputs = {name: (torch.empty((512, 64, 64), device="cuda"),
                torch.empty((512, 64), device="cuda"), torch.empty((512, 64), device="cuda"))
                for name in ("serial", "overlap")}
            def call(name):
                return partial_core[(512,)](q, data["k_cache"], data["v_cache"], data["page_table"],
                    data["seq_lens"], *outputs[name], PT_STRIDE=data["page_table"].stride(0), QS=qs,
                    OVERLAP=name == "overlap", num_warps=4, num_stages=1)
            with probe.phase("checking"):
                lengths = data["seq_lens"].tolist()
                probe.check(f"s{seed}_nonempty_splits", all(math.ceil(s / 32) > 15 * math.ceil(math.ceil(s / 32) / 16) for s in lengths),
                    reason="Representative scope requires at least one tile per split; not a generic short-input kernel.")
                resources = {}
                for name in ("serial", "overlap"):
                    compiled = call(name)
                    torch.cuda.synchronize()
                    resources[name] = codegen(compiled, probe.output.parent / f"s{seed}_{name}.ptx")
                    resources[name]["ctas_per_sm"] = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                        int(compiled.function), 128, compiled.metadata.shared)
                    resources[name]["ptx_wait1_count"] = compiled.asm["ptx"].count("wgmma.wait_group.sync.aligned 1")
                    probe.check(f"s{seed}_{name}_capacity", resources[name]["ctas_per_sm"] >= 1, observed=resources[name])
                    go, gm, gl = outputs[name]
                    probe.check(f"s{seed}_{name}_finite", bool(torch.isfinite(go).all() and torch.isfinite(gm).all()
                        and torch.isfinite(gl).all() and (gl > 0).all()))
                    samples = []
                    for b, h, split in ((0, 0, 0), (0, 1, 3), (15, 0, 15), (15, 1, 15)):
                        seq = int(lengths[b]); per = math.ceil(math.ceil(seq / 32) / 16)
                        first = split * per * 32; end = min((split + 1) * per * 32, seq)
                        rows = data["page_table"][b, first:end].long()
                        kb = data["k_cache"].view(-1, 2, 64)[rows, h].to(torch.float32)
                        vb = data["v_cache"].view(-1, 2, 64)[rows, h].to(torch.float32)
                        score = q[b, h].float() @ kb.T * qs
                        rm = score.max(1).values
                        prob = torch.exp2(score - rm[:, None]); rl = prob.sum(1)
                        ro = prob @ vb
                        pid = (b * 2 + h) * 16 + split
                        error = float(torch.linalg.vector_norm(go[pid] / gl[pid, :, None] - ro / rl[:, None])
                            / torch.linalg.vector_norm(ro / rl[:, None]))
                        logmass = float((gm[pid] + torch.log2(gl[pid]) - rm - torch.log2(rl)).abs().max())
                        observed = {"b": b, "h": h, "split": split, "normalized_l2": error, "max_logmass_error": logmass}
                        samples.append(observed)
                        probe.check(f"s{seed}_{name}_{b}_{h}_{split}", error <= 3e-3 and logmass <= 3e-3, observed=observed)
                    resources[name]["partial_checks"] = samples
                    saved = tuple(x.clone() for x in outputs[name]); call(name); torch.cuda.synchronize()
                    probe.check(f"s{seed}_{name}_repeat", all(torch.equal(a, b) for a, b in zip(saved, outputs[name])))
                sa, sm, sl = outputs["serial"]; oa, om, ol = outputs["overlap"]
                delta = float(torch.linalg.vector_norm(sa / sl[..., None] - oa / ol[..., None]) /
                    torch.linalg.vector_norm(sa / sl[..., None]))
                mass_delta = float((sm + torch.log2(sl) - om - torch.log2(ol)).abs().max())
                probe.check(f"s{seed}_all_partial_agreement", delta <= 1e-5 and mass_delta <= 1e-4,
                    observed={"normalized_l2": delta, "max_logmass_error": mass_delta})
                raw = reference.collect(data, production.kernel_fn(data))
                ok, message = reference.check_implementation(data, raw)
                probe.check(f"s{seed}_production_spec", ok, observed=message)
                work = {"seq_lens": lengths, "valid_raw_bytes": 256 * sum(lengths),
                    "tiles": 2 * sum(math.ceil(s / 32) for s in lengths),
                    "raw_ring_bytes": 12288, "converted_v_bytes": 8192,
                    "omitted": "Query normalization/new-token attention/cache writes/full merge/norm/gate are excluded only from both partial cores, included in production control."}
                row = {"seed": seed, "resources": resources, "work": work, "production_checker": message}
            with probe.phase("benchmarking"):
                paired = probe.paired(f"s{seed}_overlap_vs_serial", lambda: call("overlap"), lambda: call("serial"), reps=reps, timer=timer)
                bridge = probe.paired(f"s{seed}_partial_vs_complete", lambda: call("overlap"), lambda: production.kernel_fn(data), reps=reps, timer=timer)
            row.update(timing=paired, paired_interval=ratio_interval(paired["candidate_samples_us"], paired["control_samples_us"], 3501),
                complete_bridge=bridge)
            records.append(row); probe.result["records"] = records; probe.save()
        positive = all(r["paired_interval"]["low95"] > 1 for r in records)
        core_realized = all(r["resources"]["overlap"]["ptx_wait1_count"] > 0 for r in records)
        probe.check("alternating_wait1_lowered", core_realized, kind="diagnostic")
        probe.conclude("promising" if positive and core_realized else "diagnostic_complete",
            "Fixed async core has independent positive paired evidence; integration costs still required." if positive and core_realized else
            "Interpret fixed core timing/resources/codegen before any integration; no geometry sweep or automatic family closure.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--reps", type=int, default=61); args = parser.parse_args()
    if args.self_check:
        cpu_check()
    else:
        main(args.reps)
