"""Measure one 7B decode iteration for a fixed batch of warm contexts."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from yzllm.model import Qwen2


def warm_contexts(model, generator, batch, context, capacity):
    caches, next_ids = [], []
    for _ in range(batch):
        cache = model.new_cache(capacity)
        prompt = torch.randint(1000, 20000, (1, context), generator=generator).cuda()
        next_ids.append(model(prompt, cache).argmax(-1, keepdim=True))
        caches.append(cache)
    return caches, next_ids


@torch.inference_mode()
def measure(path, batch, context, steps):
    model = Qwen2.load(path)
    generator = torch.Generator().manual_seed(243)
    caches, next_ids = warm_contexts(model, generator, batch, context, context + steps + 4)
    times = []
    for i in range(steps + 4):
        torch.cuda.synchronize()
        start = perf_counter()
        logits = model.forward_many(list(zip(next_ids, caches, strict=True)))
        next_ids = list(logits.argmax(-1, keepdim=True).split(1))
        torch.cuda.synchronize()
        if i >= 4:
            times.append((perf_counter() - start) * 1000)
    return dict(model=str(path.resolve()), batch=batch, context=context, steps=steps, wall_ms=times,
                median_step_ms=median(times), model_sha256=hashlib.sha256(Path("yzllm/model.py").read_bytes()).hexdigest())


@torch.inference_mode()
def prefill_costs(path, batch, context, repeats):
    model = Qwen2.load(path)
    generator = torch.Generator().manual_seed(243)
    caches, next_ids = warm_contexts(model, generator, batch, context, context + 1)
    hot = list(zip(next_ids, caches, strict=True))
    cold_ids = torch.randint(1000, 20000, (1, 8192), generator=generator).cuda()
    shapes = []
    for history in (0, 2048, 6144):
        cache = model.new_cache(history + 2048)
        if history:
            for block in cold_ids[:, :history].split(2048, dim=1):
                model(block, cache)
        for chunk in (128, 512, 2048):
            shapes.append((cache, history, chunk, []))
    for i in range(repeats + 1):
        for j in range(len(shapes)):
            cache, history, chunk, times = shapes[(i + j) % len(shapes)]
            # Only the suffix is overwritten. Each history has its own initialized KV.
            for hot_cache in caches:
                hot_cache.length = context
            cache.length = history
            items = [*hot, (cold_ids[:, history:history + chunk], cache)]
            torch.cuda.synchronize()
            start = perf_counter()
            model.forward_many(items).argmax(-1).tolist()
            if i:
                times.append((perf_counter() - start) * 1000)
    return dict(model=str(path.resolve()), hot_decode=batch, hot_context=context, dtype="bfloat16",
                torch=torch.__version__, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                model_sha256=hashlib.sha256(Path("yzllm/model.py").read_bytes()).hexdigest(),
                shapes=[dict(history=h, chunk=n, wall_ms=times, median_ms=median(times))
                        for _, h, n, times in shapes])


@torch.inference_mode()
def verify(path, batch, context):
    from transformers import AutoModelForCausalLM

    tokens = torch.randint(1000, 20000, (batch, context), generator=torch.Generator().manual_seed(243)).cuda()
    ref = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                              local_files_only=True).to("cuda").eval()
    expected = []
    ids, past = tokens, None
    for _ in range(4):
        out = ref(ids, past_key_values=past, use_cache=True, logits_to_keep=1)
        expected.append(out.logits[:, -1].float().cpu())
        past = out.past_key_values
        ids = out.logits[:, -1].argmax(-1, keepdim=True)
    del ref, out, past
    gc.collect()
    torch.cuda.empty_cache()
    model = Qwen2.load(path)
    caches = [model.new_cache(context + 4) for _ in range(batch)]
    ids = tokens
    hits = 0
    worst = worst_mean = 0
    for target in expected:
        logits = model.forward_many(list(zip(ids.split(1), caches, strict=True))).float().cpu()
        diff = (logits - target).abs()
        assert torch.isfinite(diff).all()
        hits += (logits.argmax(-1) == target.argmax(-1)).sum().item()
        worst = max(worst, diff.max().item())
        worst_mean = max(worst_mean, diff.mean(-1).max().item())
        ids = target.argmax(-1, keepdim=True).cuda()
    total = len(expected) * batch
    return dict(passed=hits == total and worst <= 0.75 and worst_mean <= 0.10, top1_matches=hits,
                checked_rows=total, max_abs_error=worst, max_row_mean_abs_error=worst_mean,
                model=str(path.resolve()), context=context, batch=batch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="compare long-context batch logits against Transformers")
    mode.add_argument("--prefill-costs", action="store_true", help="measure mixed steps by cold KV history and chunk size")
    args = parser.parse_args()
    if min(args.steps, args.context, args.batch) < 1:
        parser.error("steps, context and batch must be positive")
    if args.verify:
        result = verify(args.model, args.batch, args.context)
    elif args.prefill_costs:
        result = prefill_costs(args.model, args.batch, args.context, args.steps)
    else:
        result = measure(args.model, args.batch, args.context, args.steps)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps(result))
    raise SystemExit(0 if result.get("passed", True) else 1)
