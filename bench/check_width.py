"""Check capped prefill scheduling against Transformers and real HTTP cancellation."""
import argparse
import asyncio
import gc
import json
from pathlib import Path
import weakref

import aiohttp
from aiohttp.test_utils import TestServer
import torch
from transformers import AutoModelForCausalLM

from yzllm.engine import Engine
from yzllm.scheduler import Scheduler
from yzllm.serve import Service, make_app


async def check_http(engine, width):
    service = Service(engine, "test", 8704, width + 1, 64, max_long_prefills=width)
    scheduler = service.scheduler
    async with TestServer(make_app(service)) as server, aiohttp.ClientSession() as client, asyncio.timeout(40):
        url = server.make_url("/v1/completions")
        streams = []
        try:
            for i in range(width + 2):
                stream = await client.post(url, json=dict(model="test", prompt=[1000 + i] * 4096,
                                            max_tokens=64, ignore_eos=True, stream=True))
                stream.raise_for_status()
                streams.append(stream)
            while len(scheduler.active) < width + 1 or not scheduler.waiting:
                await asyncio.sleep(.005)
            paused_id = next(reversed(scheduler.active))
            assert scheduler.active[paused_id].cache.length == 0
            paused = weakref.ref(scheduler.active[paused_id].cache)
            streams[-1].close()
            while scheduler.waiting:
                await asyncio.sleep(.005)
            streams[-2].close()
            while paused_id in scheduler.active or paused() is not None:
                await asyncio.sleep(.005)
        finally:
            for stream in streams:
                stream.close()
        while service.jobs or scheduler:
            await asyncio.sleep(.005)
        async with client.post(url, json=dict(model="test", prompt=[1000], max_tokens=1)) as result:
            result.raise_for_status()
            assert (await result.json())["usage"]["completion_tokens"] == 1


def exercise(engine, width):
    sched = Scheduler(engine, max_active=width + 3, token_budget=128,
                      prefix_cache_tokens=4096, max_long_prefills=width)
    prefix = (engine.encode("The weather in France today is", chat=False) * 64)[:256]
    sched.submit(prefix, 1)
    while sched:
        sched.step()
    prompts = {}
    for i in range(width + 1):
        text = ["What is the capital city of France? ", "The sum of two and two is ",
                "The largest ocean on Earth is "][i]
        prompt = (engine.encode(text, chat=False) * 160)[:512 + 11 * i]
        prompts[sched.submit(prompt, 4, ignore_eos=True)] = prompt
    last_long = next(reversed(prompts))
    doomed = sched.submit([1300] * 600, 2, ignore_eos=True)
    hit_prompt = prefix + engine.encode("Please continue.", chat=False)
    hit = sched.submit(hit_prompt, 4, ignore_eos=True)
    prompts[hit] = hit_prompt
    queued = sched.submit([1301], 2)
    sequences = {rid: [] for rid in prompts}
    steps = 0
    while sched:
        before = {rid: (r.cache.length, bool(r.generated)) for rid, r in sched.active.items()}
        events = sched.step()
        for e in events:
            sequences[e.request_id].append(e.token)
        if steps == 0:
            assert [e.request_id for e in events] == [hit] and events[0].cached_tokens == 256
            assert sched.active[last_long].cache.length == sched.active[doomed].cache.length == 0
            assert all(sched.active[rid].cache.length > 0 for rid in list(prompts)[:width])
            paused = weakref.ref(sched.active[doomed].cache)
            assert queued in sched.waiting and sched.cancel(queued) and sched.cancel(doomed) and paused() is None
        else:
            live_long = [rid for rid, (pos, decoding) in before.items() if rid != hit and not decoding
                         and (rid not in sched.active or sched.active[rid].cache.length > pos)]
            assert len(live_long) <= width
            assert all(rid in {e.request_id for e in events} for rid, (_, decoding) in before.items() if decoding)
        steps += 1
        assert steps < 80
    assert all(len(tokens) == 4 for tokens in sequences.values())
    return [(prompts[rid], tokens) for rid, tokens in sequences.items()]


@torch.inference_mode()
def check(path, paged_kv=False):
    engine = Engine(path)
    if paged_kv:
        engine.model.enable_paged(6, 8704)
    cases = {}
    for width in (1, 2):
        asyncio.run(check_http(engine, width))
        cases[width] = exercise(engine, width)
        if paged_kv:
            assert len(set(engine.model.paged.free)) == 6
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    ref = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                              attn_implementation="sdpa").eval().to("cuda")
    results = []
    for width, rows in cases.items():
        matches = total = 0
        for prompt, actual in rows:
            ids = torch.tensor([prompt], device="cuda")
            past = None
            for token in actual:
                out = ref(ids, past_key_values=past, use_cache=True, logits_to_keep=1)
                matches += int(out.logits[0, -1].argmax().item() == token)
                total += 1
                ids = torch.tensor([[token]], device="cuda")
                past = out.past_key_values
        results.append(dict(width=width, top1_matches=matches, checked=total, prefix_hit=256,
                            oldest_progress=True, decode_progress=True, http_disconnect=True, kv_released=True))
    return dict(passed=all(r["top1_matches"] == r["checked"] for r in results), cases=results, paged_kv=paged_kv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--paged-kv", action="store_true")
    args = parser.parse_args()
    result = check(args.model, args.paged_kv)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    raise SystemExit(0 if result["passed"] else 1)
