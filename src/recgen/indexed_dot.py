"""Optional CUDA indexed projections. Loaded only for CUDA CCE."""
import triton
import triton.language as tl


@triton.jit
def indexed_dot_fwd(H, W, I, Y, K: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    pair = tl.program_id(0).to(tl.int64)
    row = pair // K
    token = tl.load(I + pair).to(tl.int64)
    d = tl.arange(0, BLOCK)
    h = tl.load(H + row * D + d, d < D, 0.).to(tl.float32)
    w = tl.load(W + token * D + d, d < D, 0.).to(tl.float32)
    tl.store(Y + pair, tl.sum(h * w, axis=0))


@triton.jit
def indexed_dot_bwd(H, W, I, G, DH, DW, K: tl.constexpr, D: tl.constexpr,
                    BLOCK: tl.constexpr, NEED_W: tl.constexpr, NEED_H: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dh = tl.full((BLOCK,), 0., tl.float32)
    if NEED_W:
        h = tl.load(H + row * D + d, d < D, 0.).to(tl.float32)
    for k in range(K):
        token = tl.load(I + row * K + k).to(tl.int64)
        g = tl.load(G + row * K + k).to(tl.float32)
        if NEED_H:
            dh += g * tl.load(W + token * D + d, d < D, 0.).to(tl.float32)
        if NEED_W:
            tl.atomic_add(DW + token * D + d, g * h, mask=d < D)
    if NEED_H:
        tl.store(DH + row * D + d, dh, d < D)
