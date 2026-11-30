"""Measure equal total tokens distributed among different numbers of cold requests."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from bench.decode import warm_contexts
from yzllm.model import Qwen2


def kernel_group(name):
    name = name.lower()
    if any(s in name for s in ("attention", "fmha", "flash_fwd", "flashinfer")):
        return "attention"
    if any(s in name for s in ("gemm", "matmul", "gemv", "cublas")):
        return "linear"
    if any(s in name for s in ("copy", "memcpy", "catarray", "memset")):
        return "copy_cat"
    return "other"


def profile_step(step, stores):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    scope = torch.profiler.record_function
    with torch.profiler.profile(activities=activities) as prof:
        with scope("width.measured"):
            step()
    events = prof.events()
    cpu = torch.autograd.DeviceType.CPU
    op, = [e for e in events if e.device_type == cpu and e.name == "width.measured"]
    spans = []
    groups = Counter()
    names = Counter()
    for e in events:
        if e.device_type != torch.autograd.DeviceType.CUDA or e.name == "width.measured":
            continue
        a, b = max(op.time_range.start, e.time_range.start), min(op.time_range.end, e.time_range.end)
        if b > a:
            spans.append((a, b))
            groups[kernel_group(e.name)] += (b - a) / 1000
            names[e.name] += (b - a) / 1000
    if not spans:
        raise RuntimeError("profiler captured no GPU work")
    busy, last = 0, op.time_range.start
    for a, b in sorted(spans):
        busy += max(0, b - max(a, last))
        last = max(last, b)
    # Isolate cache writes by backing storage in a separate profile. Python tagging
    # is deliberately absent from both the wall timing and the launch-gap profile.
    original = torch.Tensor.copy_
    def marked(dst, *args, **kwargs):
        if dst.untyped_storage().data_ptr() in stores:
            with scope("width.kv.append"):
                return original(dst, *args, **kwargs)
        return original(dst, *args, **kwargs)
    with patch.object(torch.Tensor, "copy_", marked), torch.profiler.profile(activities=activities) as labelled:
        step()
    kv = [e for e in labelled.events() if e.device_type == cpu and e.name == "width.kv.append"]
    return dict(profiled_wall_ms=op.time_range.elapsed_us() / 1000, busy_ms=busy / 1000,
                gap_ms=(op.time_range.elapsed_us() - busy) / 1000, activities=len(spans),
                group_ms=dict(groups), kv_writes=len(kv), kv_write_ms=sum(e.device_time_total for e in kv) / 1000,
                top_kernels=names.most_common(12))


@torch.inference_mode()
def measure(args):
    model = Qwen2.load(args.model)
    rng = torch.Generator().manual_seed(243)
    hot, next_ids = warm_contexts(model, rng, args.hot, 2048, 2049)
    available = args.budget - args.hot
    suffix = torch.randint(1000, 20000, (1, available), generator=rng).cuda()
    results = []
    for history in args.histories:
        cold = []
        for _ in range(max(args.widths)):
            cache = model.new_cache(history + available)
            if history:
                ids = torch.randint(1000, 20000, (1, history), generator=rng).cuda()
                for part in ids.split(2048, dim=1):
                    model(part, cache)
            cold.append(cache)
        hot_items = list(zip(next_ids, hot, strict=True))
        batches = {}
        for width in args.widths:
            sizes = [available // width + int(i < available % width) for i in range(width)]
            parts = suffix.split(sizes, dim=1)
            batches[width] = hot_items + list(zip(parts, cold[:width], strict=True))
        def step(width):
            for cache in hot:
                cache.length = 2048
            for cache in cold[:width]:
                cache.length = history
            return model.forward_many(batches[width]).argmax(-1).tolist()
        times = {w: [] for w in args.widths}
        for rep in range(args.repeats + 3):
            start = (rep + args.order) % len(args.widths)
            for w in args.widths[start:] + args.widths[:start]:
                torch.cuda.synchronize()
                t0 = perf_counter()
                step(w)
                if rep >= 3:
                    times[w].append((perf_counter() - t0) * 1000)
        stores = {c.data.untyped_storage().data_ptr() for c in hot + cold}
        for w in args.widths:
            samples = times[w]
            row = dict(history=history, width=w, cold_tokens=[ids.numel() for ids, _ in batches[w][args.hot:]],
                       wall_ms=samples, median_ms=median(samples), p95_ms=sorted(samples)[math.ceil(.95*len(samples))-1])
            if args.profile:
                row["profile"] = profile_step(lambda: step(w), stores)
                expected = 2 * len(model.model.layers) * (args.hot + w)
                if row["profile"]["kv_writes"] != expected:
                    raise RuntimeError(f"expected {expected} KV writes at width {w}")
            results.append(row)
        del batches, cold, cache
    return dict(gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), model=str(args.model.resolve()), torch=torch.__version__,
                model_sha256=hashlib.sha256(Path("yzllm/model.py").read_bytes()).hexdigest(), hot=args.hot,
                budget=args.budget, dtype="bfloat16", repeats=args.repeats, observations=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--hot", type=int, default=4)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--histories", type=int, nargs="+", default=[0, 2048, 6144])
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--order", type=int, default=0)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if min(args.widths) < 1 or max(args.widths) > args.budget - args.hot or args.hot < 1 or args.repeats < 1 or min(args.histories) < 0 or len(set(args.widths)) != len(args.widths):
        p.error("need distinct positive widths, enough cold tokens, positive hot/repeats and nonnegative histories")
    report = measure(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
