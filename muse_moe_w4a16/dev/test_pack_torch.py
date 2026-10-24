import importlib.util, sys
import numpy as np, torch
sys.path.insert(0, "/work/muse_moe_w4a16"); sys.path.insert(0, "/work/muse_moe_w4a16/dev")
spec = importlib.util.spec_from_file_location("sub", "/work/muse_moe_w4a16/submission.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
import pack_logic as pl
g = torch.Generator().manual_seed(0)
for rows, rowmap, nt in ((8192, sub.rowmap13, 512), (4096, sub.rowmap2, 256)):
    w = torch.randint(0, 256, (rows, 2048), dtype=torch.uint8, generator=g)
    e = torch.randint(1, 16, (rows, 256), generator=g); m = torch.randint(0, 8, (rows, 256), generator=g)
    sf = ((e << 3) | m).clamp(max=0x7E).to(torch.uint8)
    codes = sub._codes(w)
    words = sub._to_i32(sub.pack_codes(torch, codes, rowmap, nt))
    scales = sub.pack_scales(torch, sf.to(torch.int64), rowmap, nt).to(torch.uint8)
    # numpy reference
    wn = w.numpy().astype(np.int64)
    cn = np.stack((wn & 15, wn >> 4), -1).reshape(rows, 4096)
    assert (codes.numpy() == cn).all()
    npw = pl.pack_codes(np, cn, rowmap, nt).astype(np.uint32)
    assert (words.numpy().view(np.uint32) == npw).all(), "words differ"
    nps = pl.pack_scales(np, sf.numpy().astype(np.int64), rowmap, nt)
    assert (scales.numpy() == nps).all(), "scales differ"
    assert words.dtype == torch.int32 and words.shape == (nt, 64, 32, 4)
    print(rows, "pack ok; scales_ok:", sub._scales_ok(sf, codes))
# scale validity checks
sf = torch.full((16, 256), 0x40, dtype=torch.uint8); c = torch.zeros((16, 4096), dtype=torch.int64)
print("normal", sub._scales_ok(sf, c))
sf2 = sf.clone(); sf2[0, 0] = 0x03; print("subnormal (expect False)", sub._scales_ok(sf2, c))
sf3 = sf.clone(); sf3[0, 0] = 0; print("zero scale zero block (expect True)", sub._scales_ok(sf3, c))
c2 = c.clone(); c2[0, 3] = 2; print("zero scale nonzero block (expect False)", sub._scales_ok(sf3, c2))
sf4 = sf.clone(); sf4[1, 1] = 0xC0; print("negative (expect False)", sub._scales_ok(sf4, c))
