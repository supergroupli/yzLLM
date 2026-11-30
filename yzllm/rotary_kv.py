"""Apply Qwen's split-half rotary embedding and store private KV rows in one launch."""
import triton
import triton.language as tl


@triton.jit
def _rotate_store(Q, K, V, COS, SIN, SLOTS, KEYS, VALUES, tokens,
                  Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr,
                  ROWS: tl.constexpr, HALF_TILE: tl.constexpr):
    token = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    head = tl.program_id(1)
    half = DIM // 2
    col = tl.arange(0, HALF_TILE)
    mask = (token[:, None] < tokens) & (col[None, :] < half)
    angle = token[:, None] * DIM + col[None, :]
    c = tl.load(COS + angle, mask, 0.).to(tl.float32)
    s = tl.load(SIN + angle, mask, 0.).to(tl.float32)
    if head < Q_HEADS:
        source = Q + ((token * Q_HEADS + head) * DIM)[:, None] + col[None, :]
        target = source
    else:
        kv_head = head - Q_HEADS
        src_row = (token * KV_HEADS + kv_head) * DIM
        slot = tl.load(SLOTS + token, token < tokens, 0)
        dst_row = (slot * KV_HEADS + kv_head) * DIM
        source = K + src_row[:, None] + col[None, :]
        target = KEYS + dst_row[:, None] + col[None, :]
        v = V + src_row[:, None] + col[None, :]
        dst = VALUES + dst_row[:, None] + col[None, :]
        tl.store(dst, tl.load(v, mask, 0.), mask)
        tl.store(dst + half, tl.load(v + half, mask, 0.), mask)
    left = tl.load(source, mask, 0.).to(tl.float32)
    right = tl.load(source + half, mask, 0.).to(tl.float32)
    # Match the eager BF16 products, including rounding before the add.
    lc = (left * c).to(tl.bfloat16).to(tl.float32)
    rs = (right * s).to(tl.bfloat16).to(tl.float32)
    rc = (right * c).to(tl.bfloat16).to(tl.float32)
    ls = (left * s).to(tl.bfloat16).to(tl.float32)
    tl.store(target, lc - rs, mask)
    tl.store(target + half, rc + ls, mask)


def rotate_store(q, k, v, cos, sin, slots, keys, values):
    tokens, heads, dim = q.shape
    rows = 1 if tokens < 16 else 8
    _rotate_store[(triton.cdiv(tokens, rows), heads + k.shape[1])](
        q, k, v, cos, sin, slots, keys, values, tokens, heads, k.shape[1], dim,
        rows, triton.next_power_of_2(dim // 2), enable_fp_fusion=False)
