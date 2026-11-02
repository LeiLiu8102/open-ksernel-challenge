"""CPU tests of the SC6 scale code (numpy only): pack/decode round trip against production's decode formula, range check and
fallback decision. Run: python3 muse_decode_layer/dev/wgs_sc6_test.py (also by the GPU harness before it trusts SC6)."""
import numpy as np


def prod_decode(b, lg_odd):
    """production group_scales for one byte: prmt -> {b, b} halves, * 16 + 0x70007000 (u32 wrap)."""
    w = (np.uint64(b) | (np.uint64(b) << np.uint64(16)))
    return np.uint32((w * np.uint64(16) + np.uint64(0x70007000)) & np.uint64(0xFFFFFFFF))


def pack(sc):
    """sc uint8 [N, 8] in 0x40..0x7F -> (lo uint32 [N], hi uint32 [N] with 16 valid bits)."""
    v = sc.astype(np.uint64) - np.uint64(0x40)
    val = np.zeros(sc.shape[0], dtype=np.uint64)
    for n in range(8):
        val |= v[:, n] << np.uint64(6 * n)
    return (val & np.uint64(0xFFFFFFFF)).astype(np.uint32), ((val >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.uint32)


def funnel_r(lo, hi, sh):
    return np.uint32((((int(hi) << 32) | int(lo)) >> sh) & 0xFFFFFFFF)


def sc6_decode(lo, hi, lg, h):
    v = int(funnel_r(lo, hi, 12 * lg + 6 * h)) & 63
    return np.uint32((v * 0x00100010 + 0x74007400) & 0xFFFFFFFF)


def check_ok(sc):
    return bool(((sc >= 0x40) & (sc <= 0x7F)).all())


def main():
    rng = np.random.default_rng(1)
    sc = rng.integers(0x40, 0x80, size=(5000, 8), dtype=np.uint8)
    sc[0] = 0x40
    sc[1] = 0x7F
    lo, hi = pack(sc)
    bad = 0
    for i in range(sc.shape[0]):
        for lg in range(4):
            for h in range(2):
                if sc6_decode(lo[i], hi[i], lg, h) != prod_decode(sc[i, 2 * lg + h], lg & 1):
                    bad += 1
    assert bad == 0, f"{bad} decode mismatches"
    assert check_ok(sc)
    for poison in (0x3F, 0x80, 0x00, 0xFF):
        s2 = sc.copy()
        s2[17, 3] = poison
        assert not check_ok(s2), poison          # prepare() must fall back to the 8-bit layout
    print("SC6 CPU tests ok: 5000 lanes x 8 fields round trip, range check rejects 0x3F/0x80/0x00/0xFF")


def gpu_pack_check():
    """torch pack_sc6 (the prepare-time packer) against the numpy reference, plus the byte layout of repack_wgs."""
    import torch
    import wgs_common as C
    rng = np.random.default_rng(2)
    sc = rng.integers(0x40, 0x80, size=(3, 2, 4, 5, 8), dtype=np.uint8)
    lo, hi = C.pack_sc6(torch.from_numpy(sc))
    nlo, nhi = pack(sc.reshape(-1, 8))
    assert (lo.numpy().reshape(-1).view(np.uint32) == nlo).all() and (hi.numpy().reshape(-1).view(np.uint16).astype(np.uint32) == nhi).all()
    print("torch pack_sc6 == numpy pack")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "muse_decode_layer/dev")
    main()
    if "--torch" in sys.argv:
        gpu_pack_check()
