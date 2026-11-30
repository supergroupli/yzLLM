"""Measure the serving model's mixed forward, input staging and greedy token transfer."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
from time import perf_counter_ns
from unittest.mock import patch

import torch

from yzllm.mix import profile_signature
from yzllm.model import Qwen2
from yzllm.paged import Page


@torch.inference_mode()
def measure(model, shape, hot_length, warmups, repeats):
    decodes, prefills, history, tokens = shape
    cold, extra = divmod(tokens - decodes, prefills)
    counts = [1] * decodes + [cold + (i < extra) for i in range(prefills)]
    offsets = [hot_length] * decodes + [history] * prefills
    caches = []
    pool = model.paged
    for offset, count in zip(offsets, counts):
        cache = model.new_cache(offset + count)
        # The history is synthetic, its physical layout and attention lengths are real.
        pages = (offset + pool.page_size - 1) // pool.page_size
        cache.pages.extend(Page(pool.free_pages) for _ in range(pages))
        caches.append(cache)
    inputs = [[1000 + i] * n for i, n in enumerate(counts)]
    times = []
    for i in range(warmups + repeats):
        for cache, offset in zip(caches, offsets):
            cache.length = offset
        start = perf_counter_ns()
        items = [(torch.tensor([ids], dtype=torch.long, device=model.device), cache)
                 for ids, cache in zip(inputs, caches)]
        model.forward_many(items).argmax(-1).tolist()
        if i >= warmups:
            times.append((perf_counter_ns() - start) / 1e6)
    return dict(decode=decodes, prefill=prefills, history=history, tokens=tokens, ms=times)


def calibrate(directory, *, device="cuda", smoke=False, repeats=3, seed=132491):
    if repeats < 1 or (device == "cpu" and not smoke):
        raise ValueError("choose positive repeats and use the smoke matrix for CPU checks")
    if smoke:
        decode_widths, prefill_widths = (0, 2), (1, 2)
        histories, budgets, hot_length, max_active = (0, 256), (16, 64, 256), 256, 4
        max_context, cache_tokens = 1024, 2048
    else:
        decode_widths, prefill_widths = (0, 4, 8, 12, 15), (1, 2, 4, 8, 16)
        histories, budgets, hot_length, max_active = (0, 2048, 6144), (32, 128, 256, 512, 1024, 2048), 2048, 16
        max_context, cache_tokens = 8704, 32768
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = Qwen2.load(directory, device=device, dtype=dtype)
    ctx = nullcontext()
    if device == "cpu":
        from bench.check_shared import cpu_storage, reference_attention
        model.paged = cpu_storage(model, max_active, max_context, cache_tokens)
        ctx = patch("yzllm.paged.flash_attn_varlen_func", reference_attention)
    else:
        model.enable_paged(max_active, max_context, shared_prefix_tokens=cache_tokens)
    model.paged.bank.zero_()
    shapes = [(d, p, h, q) for d in decode_widths for p in prefill_widths
              if d+p <= max_active for h in histories for q in budgets if q >= d+p]
    random.Random(seed).shuffle(shapes)
    with ctx:
        rows = [measure(model, shape, hot_length, 1, repeats) for shape in shapes]
    return dict(version=1, signature=profile_signature(directory, model), rows=rows,
                hot_history=hot_length, seed=seed, warmups_per_shape=1, repeats=repeats,
                matrix="smoke" if smoke else "serving", gpu_uuid=(
                    str(torch.cuda.get_device_properties(model.device).uuid) if device=="cuda" else None),
                scope="wall time from per-request ID staging through forward, argmax and host-visible token IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    profile = calibrate(args.model, device=args.device, smoke=args.smoke, repeats=args.repeats)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(profile, indent=2) + "\n")
    tmp.replace(args.out)
    print(f"Measured {len(profile['rows'])} shapes on {profile['signature']['device']}")
