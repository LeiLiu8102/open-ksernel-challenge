# --- pack begin
# Per (tile of 16 A-rows, 64-wide K group, lane): one uint4 = 4 words, word j = MMA k-step j.
# Lane (g, t) owns A-rows g and g+8 and the 16-element NVFP4 block t of the group, so a K step j
# covers physical k = 64*grp + 16*t + 4*j + {0,1,2,3} (the same permutation is applied to x).
# Each word holds 8 E2M1 codes placed so a shift + mask yields BF16x2 bit patterns
# (sign at 15/31, 3 magnitude bits at 6..8 / 22..24): value = e2m1 * 2^-126.
# slot = (A-row +8?, k offset, half, magnitude bit, sign bit)
SLOTS = (
    (0, 0, 0, 6, 15), (0, 0, 1, 22, 31),   # a0: row g,   k+0 / k+1   -> q & mask
    (1, 0, 0, 3, 12), (1, 0, 1, 19, 28),   # a1: row g+8, k+0 / k+1   -> (q << 3) & mask
    (0, 2, 0, 0, 13), (0, 2, 1, 16, 29),   # a2: row g,   k+2 / k+3   -> mag q << 6, sign q << 2
    (1, 2, 0, 9, 14), (1, 2, 1, 25, 30),   # a3: row g+8, k+2 / k+3   -> mag q >> 3, sign q << 1
)


def rowmap13(tau, r):
    """A-row r of GEMM1 tile tau -> w13 row: rows 0-7 gate 8*tau+r, rows 8-15 up 4096+8*tau+r-8."""
    return (r >> 3) * 4096 + 8 * tau + (r & 7)


def rowmap2(tau, r):
    return 16 * tau + r


def pack_codes(xp, codes, rowmap, ntiles, tile0=0):
    """codes: int64 [rows, 4096] E2M1 codes -> int64 words [ntiles, 64, 32, 4]."""
    tau = xp.arange(ntiles).reshape(-1, 1, 1, 1) + tile0
    grp = xp.arange(64).reshape(1, -1, 1, 1)
    lane = xp.arange(32).reshape(1, 1, -1, 1)
    j = xp.arange(4).reshape(1, 1, 1, -1)
    g, t = lane >> 2, lane & 3
    word = None
    for hi8, koff, h, vb, sb in SLOTS:
        rows = rowmap(tau, g + 8 * hi8)
        k = 64 * grp + 16 * t + 4 * j + koff + h
        c = codes[rows, k]
        v = ((c & 7) << vb) | ((c >> 3) << sb)
        word = v if word is None else (word | v)
    return word


def pack_scales(xp, sf, rowmap, ntiles, tile0=0):
    """sf: int64 [rows, 256] E4M3 bytes -> int64 bytes [ntiles, 8, 32, 16]; byte 2i+h of a lane's
    16 = scale of A-row g+8h, block 4*(8*sg+i)+t (group i of supergroup sg)."""
    tau = xp.arange(ntiles).reshape(-1, 1, 1, 1) + tile0
    sg = xp.arange(8).reshape(1, -1, 1, 1)
    lane = xp.arange(32).reshape(1, 1, -1, 1)
    bi = xp.arange(16).reshape(1, 1, 1, -1)
    g, t = lane >> 2, lane & 3
    rows = rowmap(tau, g + 8 * (bi & 1))
    blk = 4 * (8 * sg + (bi >> 1)) + t
    return sf[rows, blk]
# --- pack end
