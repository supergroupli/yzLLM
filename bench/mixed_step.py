"""Measure one scheduler step and its visible SSE gap on four warm decode streams."""

import argparse
import asyncio
import json
from pathlib import Path
from random import Random
import sqlite3
from time import perf_counter

import aiohttp
from aiohttp.test_utils import TestServer
import torch

from bench.trace import tokens
from yzllm.engine import Engine
from yzllm.serve import Service, make_app


async def stream(session, url, prompt, limit, ready=None):
    body = dict(model="bench", prompt=prompt, max_tokens=limit, ignore_eos=True, stream=True)
    arrivals = []
    visible = 0
    async with session.post(url, json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            if line.startswith(b"data: {"):
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(event["error"])
                for choice in event["choices"]:
                    arrivals.append(perf_counter() if choice["text"] else None)
                    visible += bool(choice["text"])
                    if ready and visible == 3 and choice["text"]:
                        ready.set()
    if len(arrivals) != limit:
        raise RuntimeError("incomplete token stream")
    return arrivals


async def measure(args):
    rng = Random(243)
    prompts = [[1000 + i, *tokens(rng, 2047)] for i in range(4)]
    cold = tokens(rng, 2048)
    service = Service(Engine(args.model), "bench", 4096, 5, 2052)
    step = service.scheduler.step
    target = None
    samples = []

    def timed_step():
        nonlocal target
        if target is None:
            return step()
        size, label = target
        scheduler = service.scheduler
        active = list(scheduler.active.values())
        if (len(active) != 4 or any(not r.generated for r in active)
                or [len(r.prompt) for r in scheduler.waiting.values()] != ([size] if size else [])):
            return step()
        # Different prompts identify the four SSE streams. Record which emitted
        # token belongs to this step, even when UTF-8 decoding buffers its text.
        offsets = {r.prompt[0]: len(r.generated) for r in active}
        target = None
        if args.nvtx:
            torch.cuda.nvtx.range_push(label)
        start = perf_counter()
        try:
            events = step()
        finally:
            end = perf_counter()
            if args.nvtx:
                torch.cuda.nvtx.range_pop()
        samples.append(dict(label=label, prefill=size, step_ms=(end - start) * 1000, offsets=offsets))
        return events

    service.scheduler.step = timed_step
    async with TestServer(make_app(service)) as server, aiohttp.ClientSession() as session:
        url = server.make_url("/v1/completions")
        await stream(session, url, prompts[0], 2)
        if args.nvtx:
            torch.cuda.cudart().cudaProfilerStart()
        try:
            for repeat in range(args.repeats):
                sizes = (0, 512, 2048)
                for i in range(3):
                    size = sizes[(i + repeat) % 3]
                    ready = [asyncio.Event() for _ in prompts]
                    async with asyncio.timeout(120), asyncio.TaskGroup() as group:
                        streams = [group.create_task(stream(session, url, prompt, 20, event))
                                   for prompt, event in zip(prompts, ready, strict=True)]
                        await asyncio.gather(*(event.wait() for event in ready))
                        label = f"yzllm-mixed-{repeat}-{size}"
                        target = (size, label)
                        if size:
                            group.create_task(stream(session, url, cold[:size], 1))
                    if target is not None or samples[-1]["label"] != label:
                        raise RuntimeError(f"missed requested batch {label}")
                    sample = samples[-1]
                    offsets = sample.pop("offsets")
                    gaps = []
                    for prompt, task in zip(prompts, streams, strict=True):
                        offset = offsets[prompt[0]]
                        arrivals = task.result()
                        before = max(t for t in arrivals[:offset] if t is not None)
                        after = next(t for t in arrivals[offset:] if t is not None)
                        gaps.append((after - before) * 1000)
                    sample["visible_gap_ms"] = gaps
        finally:
            if args.nvtx:
                torch.cuda.cudart().cudaProfilerStop()
    return dict(model=str(args.model.resolve()), context=2048, decode=4, nvtx=args.nvtx, samples=samples)


def gpu_times(report, database):
    """Intersect device activity with the synchronized NVTX step, merging overlap."""
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        activities = ["CUPTI_ACTIVITY_KIND_" + kind for kind in ("KERNEL", "MEMCPY", "MEMSET")]
        if activities[0] not in tables:
            raise ValueError("Nsight export contains no kernel activity")
        sql = " UNION ALL ".join(f"SELECT start,end FROM {t}" for t in activities if t in tables)
        for row in report["samples"]:
            start, end = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=? AND end IS NOT NULL",
                                    (row["label"],)).fetchone()
            ops = db.execute(f"SELECT * FROM ({sql}) WHERE start < ? AND end > ? ORDER BY start", (end, start))
            busy = 0
            last = start
            first = None
            for a, b in ops:
                if first is None:
                    first = a
                busy += max(0, min(b, end) - max(a, last))
                last = max(last, b)
            if first is None:
                raise ValueError(f"missing GPU activity for {row['label']}")
            previous, = db.execute(f"SELECT MAX(end) FROM ({sql}) WHERE end <= ?", (first,)).fetchone()
            row.update(gpu_busy_ms=busy / 1e6, step_idle_ms=(end - start - busy) / 1e6,
                       interbatch_gpu_gap_ms=(first - previous) / 1e6)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--nvtx", action="store_true", help="mark measured steps for Nsight Systems")
    parser.add_argument("--analyze", nargs=2, type=Path, metavar=("SAMPLES", "NSYS_SQLITE"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.analyze:
        sample_file, db_file = args.analyze
        result = gpu_times(json.loads(sample_file.read_text()), db_file)
    elif args.model and args.repeats > 0:
        result = asyncio.run(measure(args))
    else:
        parser.error("provide a model and positive repeat count, or a trace to analyze")
    with args.out.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
