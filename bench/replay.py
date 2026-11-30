"""Replay a trace against a local OpenAI-compatible streaming completion endpoint."""

import asyncio
import gzip
import itertools
import json
import math
import re
from time import perf_counter

import aiohttp


def percentile(values, percent):
    values = sorted(values)
    return values[max(0, math.ceil(percent / 100 * len(values)) - 1)] if values else None


async def request(session, url, model, row):
    payload = dict(model=model, prompt=row["prompt"], max_tokens=row["output"],
                   temperature=0, top_p=1, repetition_penalty=1, ignore_eos=True, stream=True,
                   stream_options={"include_usage": True})
    sent = perf_counter()
    chunks = []
    usage = {}
    finished = False
    server_id = queue_ms = None
    async with session.post(url, json=payload) as response:
        if response.status != 200:
            raise RuntimeError(f"{row['id']}: HTTP {response.status}: {(await response.text())[:500]}")
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                finished = True
                break
            event = json.loads(data)
            server_id = event.get("id") or server_id
            if event.get("metrics"):
                queue_ms = event["metrics"].get("queue_time_ms", queue_ms)
            if "error" in event:
                raise RuntimeError(f"{row['id']}: {event['error']}")
            for choice in event.get("choices", []):
                if choice.get("text"):
                    chunks.append(perf_counter())
            usage = event.get("usage") or usage
    ended = perf_counter()
    if row["kind"] == "prime" and not chunks:
        chunks.append(ended)  # Cache priming does not contribute a latency sample.
    if not finished or not chunks:
        raise ValueError(f"{row['id']}: incomplete stream or no visible output")
    n_in, n_out = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if (n_in, n_out) != (len(row["prompt"]), row["output"]):
        raise ValueError(f"{row['id']}: unexpected token accounting: {usage}")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return dict(id=row["id"], kind=row["kind"], server_id=server_id, queue_ms=queue_ms,
                prompt_tokens=n_in, output_tokens=n_out,
                cached_tokens=cached, sent=sent, ended=ended,
                ttft_ms=1000 * (chunks[0] - sent), e2e_ms=1000 * (ended - sent),
                tpot_ms=1000 * (chunks[-1] - chunks[0]) / (n_out - 1) if n_out > 1 else None,
                chunk_gaps_ms=[1000 * (b - a) for a, b in zip(chunks, chunks[1:])])


def summarize(rows, elapsed, ttft_limit, tpot_limit):
    by_kind = {}
    for kind in sorted({r["kind"] for r in rows}):
        group = [r for r in rows if r["kind"] == kind]
        by_kind[kind] = dict(n=len(group), ttft_p95_ms=percentile([r["ttft_ms"] for r in group], 95),
                             e2e_p95_ms=percentile([r["e2e_ms"] for r in group], 95),
                             tpot_p95_ms=percentile([r["tpot_ms"] for r in group], 95),
                             chunk_gap_p95_ms=percentile([g for r in group for g in r["chunk_gaps_ms"]], 95))
        if all(r["queue_ms"] is not None for r in group):
            by_kind[kind]["queue_p95_ms"] = percentile([r["queue_ms"] for r in group], 95)
    cached = [r["cached_tokens"] for r in rows]
    uncached = sum(r["prompt_tokens"] for r in rows) - sum(cached) if None not in cached else None
    good = sum(r["ttft_ms"] <= ttft_limit and r["tpot_ms"] <= tpot_limit for r in rows)
    return dict(requests=len(rows), elapsed_s=elapsed, req_s=len(rows) / elapsed, good_req_s=good / elapsed,
                good_requests=good, uncached_input_tok_s=uncached / elapsed if uncached is not None else None,
                dispatch_lag_p95_ms=percentile([r["dispatch_lag_ms"] for r in rows], 95), by_kind=by_kind)


async def server_times(session, port):
    totals = {}
    async with session.get(f"http://127.0.0.1:{port}/metrics") as response:
        if response.status != 200:
            return totals
        for line in (await response.text()).splitlines():
            match = re.fullmatch(r"([\w:]+_(?:sum|count))(?:\{.*\})?\s+([\deE.+-]+)", line)
            if match and any(s in match[1] for s in ("queue_time", "prefill_time", "time_in_queue")):
                totals[match[1]] = totals.get(match[1], 0) + float(match[2])
    return totals


async def replay(trace, port, model, directory, ttft_limit, tpot_limit, trial_prefix="", timings=None):
    url = f"http://127.0.0.1:{port}/v1/completions"
    timeout = aiohttp.ClientTimeout(total=180)
    summaries = {}
    # Use one local TCP connection per request across engines. A server closing an
    # idle keep-alive socket between trials must not invalidate the next POST.
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        with gzip.open(trace, "rt") as stream, (directory / "requests.jsonl").open("x") as raw:
            for trial, group in itertools.groupby(map(json.loads, stream), key=lambda r: r["trial"]):
                if not trial.startswith(trial_prefix):
                    continue
                measured = []
                for row in group:
                    if row["kind"] in ("warmup", "prime"):
                        await request(session, url, model, row)
                    else:
                        measured.append(row)
                before = await server_times(session, port)
                start = perf_counter()

                async def dispatch(row):
                    await asyncio.sleep(max(0, start + row["at_s"] - perf_counter()))
                    try:
                        result = await request(session, url, model, row)
                    except Exception as exc:
                        raise RuntimeError(f"request {row['id']} failed: {exc!r}") from exc
                    result["sent"] -= start
                    result["ended"] -= start
                    result["at_s"] = row["at_s"]
                    result["dispatch_lag_ms"] = 1000 * (result["sent"] - row["at_s"])
                    return result

                rows = await asyncio.gather(*(dispatch(row) for row in measured))
                if timings == "sglang":
                    with (directory / "server.log").open(errors="replace") as server_log:
                        pattern = r"ReqTimeStats\(rid=([^,]+),.*?queue_duration=([0-9.]+)ms"
                        times = {rid: float(ms) for rid, ms in re.findall(pattern, server_log.read())}
                    for row in rows:
                        row["queue_ms"] = times.get(row["server_id"])
                if timings and any(row["queue_ms"] is None for row in rows):
                    raise ValueError(f"{trial}: missing per-request server queue times")
                for row in rows:
                    raw.write(json.dumps(row) + "\n")
                raw.flush()
                elapsed = max(r["ended"] for r in rows)
                summaries[trial] = summarize(rows, elapsed, ttft_limit, tpot_limit)
                after = await server_times(session, port)
                summaries[trial]["server_counter_deltas"] = {k: v - before.get(k, 0) for k, v in after.items()}
                (directory / "trials.json").write_text(json.dumps(summaries, indent=2) + "\n")
                print(trial, json.dumps(summaries[trial]), flush=True)
            if not summaries:
                raise ValueError(f"trace contained no trials matching {trial_prefix!r}")
