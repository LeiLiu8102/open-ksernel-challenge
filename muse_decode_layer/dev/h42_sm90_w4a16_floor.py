"""H42: mature SM90 CUTLASS W4A16 optimistic floor on real hot-expert M cohorts."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PROBLEM = ROOT / "muse_decode_layer"
MOE = ROOT / "muse_moe_w4a16"
CONTROL = MOE / "dev/versions/submission_h31_static.py"
MS = (32, 48, 64, 96)
PRIMARY_M = 48
REPS = 96

sys.path.insert(0, str(MOE))


def load(path, name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    from probe import Probe

    with Probe("H42", __file__) as probe:
        import flashinfer
        import torch
        from bench import Timer
        from flashinfer.fused_moe import (
            BackendOptions,
            CutlassW4A16Config,
            ExpertConfig,
            MoEActivationPack,
            MoEConfig,
            MoELayer,
            MoEWeightPack,
            QuantConfig,
            QuantFormat,
            RoutingConfig,
        )

        ref = load(MOE / "reference.py", "moe_reference_h42")
        nvfp4 = load(MOE / "nvfp4.py", "moe_nvfp4_h42")
        prod = load(CONTROL, "moe_control_h42")
        probe.result["source"] = {
            "control_sha256": hashlib.sha256(CONTROL.read_bytes()).hexdigest(),
            "flashinfer_version": flashinfer.__version__,
            "m_values": list(MS),
            "primary_m": PRIMARY_M,
        }

        with probe.phase("preparing"):
            weights = ref.generate_weights(ref.WEIGHTS_SEED)
            control_state = prod.prepare(weights)
            probe.check(
                "control_fast_path",
                bool(control_state.get("mine")),
                reason="compare against the optimized H31 expert core used by the decode layer",
            )
            w1 = nvfp4.dequantize(
                weights["w13"][0], weights["w13_sf"][0], weights["w13_gs"][0]
            ).to(torch.bfloat16)[None]
            w2 = nvfp4.dequantize(
                weights["w2"][0], weights["w2_sf"][0], weights["w2_gs"][0]
            ).to(torch.bfloat16)[None]
            config = MoEConfig(
                routing=RoutingConfig(num_experts=1, top_k=1),
                quant=QuantConfig(weight=QuantFormat.MXFP4),
                experts=ExpertConfig(intermediate_size=4096),
                backend=BackendOptions((CutlassW4A16Config(),)),
            )
            view = CutlassW4A16Config.prepare_weights(
                w1,
                w2,
                num_local_experts=1,
                hidden_size=4096,
                intermediate_size=4096,
                activation=config.activation,
                device=w1.device,
            )
            weight_pack = MoEWeightPack()
            weight_pack.prepare_for("cutlass_w4a16", view)
            layer = MoELayer(config, device=w1.device)
            probe.check(
                "sm90_backend_available",
                any(r.backend_key == "cutlass_w4a16" for r in layer.runners),
                observed=[r.backend_key for r in layer.runners],
                reason="use the installed production Hopper mixed-input runner",
            )
            del w1, w2
            torch.cuda.empty_cache()

        rows = []
        for m in MS:
            data = prod._gen_input(m, 420000 + m)
            data["topk_ids"].fill_(32)
            data["topk_ids"][:, 0].zero_()
            data["topk_weights"].zero_()
            data["topk_weights"][:, 0].fill_(1.0)
            act = MoEActivationPack(
                hidden_states_q=data["hidden_states"],
                hidden_states_scale=None,
                topk_ids=torch.zeros((m, 1), dtype=torch.int32, device="cuda"),
                topk_weights=torch.ones((m, 1), dtype=torch.float32, device="cuda"),
            )
            with probe.phase("checking"):
                control_out = prod.kernel_fn(data, control_state)
                ok, message = ref.check_implementation(data, control_out, weights)
                probe.check(
                    f"m{m}_control_correct",
                    ok,
                    observed=message,
                    reason="unmodified standalone task checker on one real active expert cohort",
                )
                floor_out = layer(act, weight_pack)
                probe.check(
                    f"m{m}_floor_launch",
                    tuple(floor_out.shape) == (m, 4096)
                    and floor_out.dtype == torch.bfloat16
                    and bool(torch.isfinite(floor_out).all()),
                    observed={"shape": list(floor_out.shape), "dtype": str(floor_out.dtype)},
                    reason="the optimistic production schedule must launch and return finite BF16 output",
                )
                probe.check(
                    f"m{m}_winner",
                    layer.winner_backend == "cutlass_w4a16",
                    observed=layer.winner_backend,
                )
            timer = Timer(REPS)
            timing = probe.paired(
                f"m{m}",
                lambda: layer(act, weight_pack),
                lambda: prod.kernel_fn(data, control_state),
                reps=REPS,
                timer=timer,
            )
            probe.check(f"m{m}_positive", timing["ratio_valid"])
            rows.append({"m": m, **timing})
            del data, act, floor_out, control_out, timer
            torch.cuda.empty_cache()

        by_m = {row["m"]: row["speedup"] for row in rows}
        primary = by_m[PRIMARY_M]
        minimum = min(by_m.values())
        report = {
            "speedup_control_over_optimistic_floor": by_m,
            "primary_speedup": primary,
            "minimum_speedup": minimum,
            "adaptation_headroom_gate": primary >= 1.20 and minimum >= 1.05,
            "base_rejected": primary <= 1.0,
            "interpretation": (
                "This is an optimistic schedule floor: MXFP4 K32 semantics and no task post-norm. "
                "It is not a correct candidate or an additive stage estimate."
            ),
        }
        probe.result["summary"] = report
        probe.save()
        if report["adaptation_headroom_gate"]:
            probe.conclude(
                "promising",
                "mature SM90 base has enough optimistic margin to justify native K16-scale adaptation",
            )
        elif report["base_rejected"]:
            probe.conclude(
                "diagnostic_complete",
                "reject this mature-base transfer before native K16-scale adaptation",
            )
        else:
            probe.conclude(
                "diagnostic_complete",
                "mature base is positive but lacks preregistered adaptation margin",
            )


if __name__ == "__main__":
    main()
