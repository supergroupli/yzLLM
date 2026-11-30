"""Exercise mixed prefill/decode, late admission, cancellation and KV release."""

import argparse
import asyncio
import gc
import json
from pathlib import Path
import weakref
from unittest.mock import patch

import torch
import aiohttp
from aiohttp.test_utils import TestServer
from transformers import AutoModelForCausalLM, DynamicCache

from yzllm.engine import Engine
from yzllm.scheduler import Scheduler
from yzllm.serve import Service, make_app


async def check_disconnect(engine):
    service = Service(engine, "bench", 1024, 1, 128, queue_timings=True)
    scheduler = service.scheduler
    body = dict(model="bench", prompt=[1000], max_tokens=512, ignore_eos=True, stream=True)
    async with TestServer(make_app(service)) as server, aiohttp.ClientSession() as session, asyncio.timeout(15):
        url = server.make_url("/v1/completions")
        async with session.post(url, json=body) as active:
            active.raise_for_status()
            assert (await active.content.readline()).startswith(b"data: ")
            rid, = scheduler.active
            cache = weakref.ref(scheduler.active[rid].cache)
            async with session.post(url, json=body) as queued:
                queued.raise_for_status()
                while not scheduler.waiting:
                    await asyncio.sleep(0.005)
            while scheduler.waiting:
                await asyncio.sleep(0.005)
            assert rid in scheduler.active
        while service.jobs or scheduler or cache() is not None:
            await asyncio.sleep(0.005)
        async with session.post(url, json=dict(body, max_tokens=1, stream=False)) as response:
            response.raise_for_status()
            result = await response.json()
            assert result["usage"]["completion_tokens"] == 1 and result["metrics"]["queue_time_ms"] >= 0


def exercise(path, dtype):
    engine = Engine(path, dtype=dtype)
    asyncio.run(check_disconnect(engine))
    prompts = [engine.encode(p) for p in ("法国的首都是哪里？只回答城市名。", "What is 2 + 2?", "Write one short sentence.")]
    refs = [engine.generate(prompt, 8) for prompt in prompts]
    scheduler = Scheduler(engine, max_active=2, token_budget=27)
    first = scheduler.submit(prompts[0], 8)
    doomed = scheduler.submit(prompts[1], 8)
    queued = scheduler.submit(prompts[2], 8)
    rows = {first: []}
    history, cache_ids = [], weakref.WeakKeyDictionary()
    serial = 0
    forward = engine.model.forward_many

    def capture(items):
        nonlocal serial
        spans = []
        for ids, cache in items:
            if cache not in cache_ids:
                serial += 1
                cache_ids[cache] = serial
            spans.append((cache_ids[cache], cache.length, ids.flatten().tolist()))
        logits = forward(items)
        history.append((spans, logits.float().cpu()))
        return logits

    with patch.object(engine.model, "forward_many", capture):
        for event in scheduler.step():
            rows[event.request_id].append(event.token)
        old_cache = weakref.ref(scheduler.active[doomed].cache)
        assert scheduler.cancel(doomed) and scheduler.cancel(queued)
        assert old_cache() is None and not scheduler.cancel(doomed)
        second = scheduler.submit(prompts[1], 8)
        third = scheduler.submit(prompts[2], 8)
        rows.update({second: [], third: []})
        while scheduler:
            for event in scheduler.step():
                rows[event.request_id].append(event.token)
    actual = list(rows.values())
    # A full reservation prevents a second admission until cancellation.
    cap = len(prompts[0]) + 7
    limited = Scheduler(engine, max_active=2, token_budget=4, max_live_tokens=cap)
    a, b = [limited.submit(prompts[0], 8) for _ in range(2)]
    limited.step()
    assert list(limited.active) == [a] and list(limited.waiting) == [b]
    assert limited.cancel(a)
    limited.step()
    assert list(limited.active) == [b] and limited.cancel(b) and not limited
    return history, dict(model=str(path.resolve()), dtype=str(dtype), greedy_ids=actual, solo_ids=refs,
                         active_cancel=True, queued_cancel=True, kv_released=True, late_admission=True,
                         http_active_and_queued_disconnect=True, served_after_disconnect=True)


@torch.inference_mode()
def check(path, dtype):
    history, result = exercise(path, dtype)
    gc.collect()
    torch.cuda.empty_cache()
    reference = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=dtype, attn_implementation="sdpa").to("cuda").eval()
    owners = []
    past = None
    worst = worst_mean = 0
    hits = total = 0
    for spans, actual in history:
        active_ids = {owner for owner, _, _ in spans}
        keep = [i for i, owner in enumerate(owners) if owner in active_ids]
        if len(keep) != len(owners):
            trimmed = DynamicCache(config=reference.config)
            indices = torch.tensor(keep, device="cuda", dtype=torch.long)
            for i, layer in enumerate(past.layers):
                trimmed.update(layer.keys.index_select(-2, indices), layer.values.index_select(-2, indices), i)
            past = trimmed
            owners = [owners[i] for i in keep]
        inputs, positions, ends = [], [], []
        for owner, start, tokens in spans:
            inputs.extend(tokens)
            positions.extend(range(start, start + len(tokens)))
            owners.extend([owner] * len(tokens))
            ends.append(len(inputs) - 1)
        # One packed reference forward with an independent block-diagonal causal mask.
        owner_ids = torch.tensor(owners, device="cuda")
        chronological = torch.arange(len(owners), device="cuda")
        n = len(inputs)
        mask = ((owner_ids[-n:, None] == owner_ids[None, :]) &
                (chronological[-n:, None] >= chronological[None, :]))
        # With a single live sequence the native reference can dispatch regular
        # causal prefill/decode, exactly as it would outside a packed batch.
        out = reference(torch.tensor([inputs], device="cuda"), position_ids=torch.tensor([positions], device="cuda"),
                        attention_mask=mask[None, None] if len(spans) > 1 else None, past_key_values=past, use_cache=True,
                        logits_to_keep=torch.tensor(ends, device="cuda"))
        past = out.past_key_values
        expected = out.logits[0].float().cpu()
        diff = (expected - actual).abs()
        assert torch.isfinite(diff).all()
        worst = max(worst, diff.max().item())
        worst_mean = max(worst_mean, diff.mean(-1).max().item())
        hits += (expected.argmax(-1) == actual.argmax(-1)).sum().item()
        total += len(spans)
    result.update(packed_reference_top1_matches=hits, checked_rows=total,
                  max_abs_logit_error=worst, max_row_mean_abs_logit_error=worst_mean)
    max_abs, max_mean = (0.003, 0.0003) if dtype == torch.float32 else (0.75, 0.10)
    result["passed"] = hits == total and worst <= max_abs and worst_mean <= max_mean
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    args = parser.parse_args()
    result = check(args.model, getattr(torch, args.dtype))
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps(result))
    raise SystemExit(0 if result["passed"] else 1)
