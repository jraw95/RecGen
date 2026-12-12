"""Optional CUDA indexed projections. Loaded only for CUDA CCE."""
import triton
import triton.language as tl


@triton.jit
def indexed_dot_fwd(
    H,
    W,
    I,
    Y,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """1 CTA per row: keeps H[row] in registers/SRAM across all K token dot products."""
    row = tl.program_id(0).to(tl.int64)
    h_base = H + row * D
    for k0 in range(0, K, BLOCK_K):
        ks = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        k_mask = ks < K
        tok_ids = tl.load(I + row * K + ks, mask=k_mask, other=0).to(tl.int64)
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            ds = (d0 + tl.arange(0, BLOCK_D)).to(tl.int64)
            d_mask = ds < D
            h_vec = tl.load(h_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            w_tile = tl.load(
                W + tok_ids[:, None] * D + ds[None, :],
                mask=k_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w_tile * h_vec[None, :], axis=1)
        tl.store(Y + row * K + ks, acc, mask=k_mask)


@triton.jit
def indexed_dot_bwd(
    H,
    W,
    I,
    G,
    DH,
    DW,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_W: tl.constexpr,
    NEED_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = (tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    d_mask = d < D
    dh = tl.full((BLOCK,), 0.0, tl.float32)
    if NEED_W:
        h = tl.load(H + row * D + d, mask=d_mask, other=0.0).to(tl.float32)
    for k in range(K):
        token = tl.load(I + row * K + k).to(tl.int64)
        g = tl.load(G + row * K + k).to(tl.float32)
        if NEED_H:
            dh += g * tl.load(W + token * D + d, mask=d_mask, other=0.0).to(tl.float32)
        if NEED_W:
            tl.atomic_add(DW + token * D + d, g * h, mask=d_mask)
    if NEED_H:
        tl.store(DH + row * D + d, dh, mask=d_mask)
