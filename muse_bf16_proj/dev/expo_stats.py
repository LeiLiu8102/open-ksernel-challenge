"""H08 prep: exponent statistics of the generated weights (CPU only)."""
import math, sys, torch
sys.path.insert(0, "muse_bf16_proj")
import reference
w = reference.generate_weights(reference.WEIGHTS_SEED, device="cpu")
hi = w["router"].to(torch.bfloat16)
lo = (w["router"] - hi.float()).to(torch.bfloat16)
tensors = {k: v for k, v in w.items() if k != "router"}
tensors["router_hi"], tensors["router_lo"] = hi, lo
for name, t in tensors.items():
    bits = t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    h7 = (bits >> 8) & 0x7F                 # exponent's top 7 bits (sign excluded)
    counts = torch.bincount(h7.flatten(), minlength=128).double()
    total = counts.sum()
    p = counts[counts > 0] / total
    ent_exp = float(-(p * p.log2()).sum())  # entropy of the 7-bit field
    best = max(range(0, 121), key=lambda b: float(counts[b:b + 8].sum()))
    esc = 1 - float(counts[best:best + 8].sum() / total)
    zeros = int((bits & 0x7FFF == 0).sum())
    print(f"{name:10s} n={int(total):9d} top7-entropy {ent_exp:4.2f} bits | best window [{best},{best + 7}] "
          f"escapes {esc:.2e} ({int(esc * total)}) | zeros {zeros} | range {int(h7.min())}..{int(h7.max())}")
