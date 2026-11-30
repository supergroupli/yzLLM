"""Single-launch BF16 RMSNorm for the 512 × 3584 Qwen prefill tile."""
from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .model import eager_rms_norm


@triton.jit
def _rms512(X, W, Y, EPS: tl.constexpr):
    row = tl.program_id(0) * 3584
    col = tl.arange(0, 128)
    partial = tl.full((128,), 0, tl.float32)
    # The eager FP32 mean uses float4 loads, 32 lanes and 28 rounds.
    for chunk in tl.static_range(28):
        x = tl.load(X + row + chunk * 128 + col).to(tl.float32)
        partial += x * x
    lane = tl.arange(0, 32)
    total = tl.gather(partial, 4 * lane, 0)
    for part in tl.static_range(1, 4):
        total += tl.gather(partial, 4 * lane + part, 0)
    for level in tl.static_range(5):
        total += tl.gather(total, (lane + (16 >> level)) % 32, 0)
    mean = tl.sum(tl.where(lane == 0, total, 0.), 0) * (1. / 3584)
    inv = libdevice.rsqrt(mean + EPS)
    i = tl.arange(0, 4096)
    x = tl.load(X + row + i, i < 3584, 0).to(tl.float32)
    w = tl.load(W + i, i < 3584, 0).to(tl.float32)
    normalized = (x * inv).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + row + i, normalized * w, i < 3584)


def rms512(x, weight, eps):
    if (x.shape != (1, 512, 3584) or weight.shape != (3584,) or not x.is_cuda or
            x.dtype != torch.bfloat16 or weight.dtype != x.dtype or weight.device != x.device or
            not x.is_contiguous() or not weight.is_contiguous() or
            (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))):
        return eager_rms_norm(x, weight, eps)

    # Triton selects a device and stream from this thread's CUDA context.
    device = x.get_device()
    guard = torch.cuda.device(device) if device != torch.cuda.current_device() else nullcontext()
    with guard:
        out = torch.empty_like(x)
        _rms512[(512,)](x, weight, out, eps, enable_fp_fusion=False)
        return out
