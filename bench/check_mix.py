"""Check measured allocation, real mixed HTTP completions and live cancellation."""
import argparse
import asyncio
from contextlib import nullcontext
import json
from pathlib import Path
import random
from threading import get_ident
from types import SimpleNamespace
import weakref
from unittest.mock import patch

import aiohttp
from aiohttp.test_utils import TestServer
import torch

from bench.check_shared import cpu_storage, reference_attention
from bench.replay import request
from bench.trace import tokens
from yzllm.engine import Engine
from yzllm.mix import MeasuredMix
from yzllm.serve import Service, make_app


def check_policy():
    def make_rows(big_ms):
        return [dict(decode=d, prefill=p, history=h, tokens=q, ms=[t+h/256])
                for d in (0, 1) for p in (1, 2) for h in (0, 256)
                for q, t in [(16, 10), (64, 25), (256, big_ms)]]

    def row(length, generated=False):
        return SimpleNamespace(prompt=range(length), cache=SimpleNamespace(length=0),
                               generated=[1] if generated else [], first_output_at=1, enqueued_at=.99)

    fast, slow = (MeasuredMix(make_rows(t)) for t in (30, 200))
    hot, long = row(8, True), row(256)
    batch = [(0, hot), (1, long)]
    faster, slower = (policy.plan(batch, 256, 1) for policy in (fast, slow))
    assert faster[0] == slower[0] == (0, hot, 1)
    assert faster[1][2] == 255 and slower[1][2] == 63
    assert slow.estimate(1, 1, 128, 40) == 18
    assert fast.plan(batch[:1], 16, 1) == [(0, hot, 1)]
    deadline = MeasuredMix(make_rows(70))
    overdue = row(8192)
    overdue.enqueued_at = -1
    mixed = deadline.plan([(0, hot), (1, overdue)], 256, 1)
    assert mixed == [(0, hot, 1), (1, overdue, 63)]
    assert deadline.plan([(1, overdue)], 256, 1) == [(1, overdue, 256)]
    recovery = MeasuredMix(make_rows(44))
    assert recovery.plan([(0, hot), (1, overdue)], 256, 1)[1][2] == 255
    assert recovery.plan([(0, hot), (1, overdue)], 256, 1.040)[1][2] == 63
    # If every candidate exceeds the deadline, choose the quickest positive step.
    tight = MeasuredMix(make_rows(70), step_ms=5)
    assert tight.plan([(0, hot), (1, overdue)], 256, 1) == [(0, hot, 1), (1, overdue, 15)]
    for now in (1, 3):
        for cap in (4, 16, 64, 127, 256):
            other = row(5)
            requests = batch + [(2, row(800)), (3, other)]
            plan = slow.plan(requests, cap, now)
            offered = {rid: count for rid, _, count in plan}
            assert offered[0] == 1 and offered[1] > 0 and sum(offered.values()) <= cap
            assert all(0 < n <= (1 if r.generated else len(r.prompt)-r.cache.length) for _, r, n in plan)
    return dict(fast_table_cold_tokens=faster[1][2], slow_table_cold_tokens=slower[1][2])


async def http(model_path, profile, device="cpu"):
    engine = Engine(model_path, device=device, dtype=torch.float32 if device == "cpu" else torch.bfloat16)

    def storage(slots, max_context, *, shared_prefix_tokens):
        engine.model.paged = cpu_storage(engine.model, slots, max_context, shared_prefix_tokens)

    with patch.object(engine.model, "enable_paged", storage) if device == "cpu" else nullcontext():
        service = Service(engine, "bench", 4608, 4, 256, 8192, shared_prefix_pages=True, mix_profile=profile)
    sched = service.scheduler
    original = sched._plan
    mixed_steps = []
    worker_threads = set()

    def record():
        worker_threads.add(get_ident())
        plan = original()
        decode = sum(bool(r.generated) for _, r, _ in plan)
        cold = [n for _, r, n in plan if not r.generated]
        if decode and cold:
            mixed_steps.append(dict(decode=decode, prefill=cold))
        return plan

    sched._plan = record
    rng = random.Random(771239)
    prefix = tokens(rng, 2048)
    async with TestServer(make_app(service)) as server, aiohttp.ClientSession() as client, asyncio.timeout(240):
        url = server.make_url("/v1/completions")

        async def completion(kind, prompt, n):
            return await request(client, url, "bench", dict(id=kind, kind=kind, prompt=prompt, output=n))

        await completion("prime", prefix+[24000], 1)
        body = dict(model="bench", prompt=prefix+[25123], max_tokens=256, ignore_eos=True, stream=True)
        async with client.post(url, json=body) as cancelled:
            cancelled.raise_for_status()
            assert (await cancelled.content.readline()).startswith(b"data:")
            rid, = sched.active
            cache = weakref.ref(sched.active[rid].cache)
            followup = asyncio.create_task(completion("followup", prefix+[25124], 8))
            cold = asyncio.create_task(completion("cold", tokens(rng, 4096), 4))
            while not mixed_steps:
                await asyncio.sleep(.005)
        followup, cold = await asyncio.gather(followup, cold)
        assert followup["cached_tokens"] == 2048 and cold["cached_tokens"] == 0
        while cache() is not None or service.jobs or sched:
            await asyncio.sleep(.01)
        survivor = await completion("followup", prefix+[25125], 2)
        assert survivor["cached_tokens"] == 2048
    assert len(engine.model.paged.free) == 4
    assert len(worker_threads) == 1 and get_ident() not in worker_threads
    assert len(engine.model.paged.free_pages) == engine.model.paged.bank.shape[2] - sched.prefix_cache.size
    return dict(model=str(model_path), device=device, measured_shapes=len(json.loads(profile.read_text())["rows"]),
                followup_cached_tokens=followup["cached_tokens"], cold_cached_tokens=cold["cached_tokens"],
                cancelled_cache_released=True, served_after_cancel=survivor["output_tokens"],
                output_tokens=[followup["output_tokens"], cold["output_tokens"]], mixed_steps=mixed_steps,
                model_step_threads=len(worker_threads))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = check_policy()
    if args.model:
        with patch("yzllm.paged.flash_attn_varlen_func", reference_attention) if args.device=="cpu" else nullcontext():
            result.update(asyncio.run(http(args.model, args.profile, args.device)))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2)+"\n")
    print(result)
