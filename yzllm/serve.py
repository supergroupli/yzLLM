"""Loopback serving for greedy /v1/completions (text or a single list of token IDs)."""

import argparse
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
import time
from uuid import uuid4

from aiohttp import web
from tokenizers.decoders import DecodeStream

from .engine import Engine
from .scheduler import Scheduler


@dataclass
class Job:
    ids: list[int]
    limit: int
    ignore_eos: bool
    output: asyncio.Queue = field(default_factory=asyncio.Queue)
    cancelled: bool = False
    enqueued_at: float | None = None


class Service:
    def __init__(self, engine, name, max_context, max_active, token_budget, prefix_cache_tokens=0, *,
                 queue_timings=False, max_long_prefills=None, paged_kv=False, shared_prefix_pages=False,
                 mix_profile=None, mix_step_ms=50, mix_first_ms=1000, protect_reused_prefixes=False):
        self.engine = engine
        self.name = name
        self.queue_timings = queue_timings
        self.max_context = min(engine.model.max_context, max_context)
        if shared_prefix_pages or paged_kv:
            engine.model.enable_paged(max_active, self.max_context,
                                      shared_prefix_tokens=prefix_cache_tokens if shared_prefix_pages else None)
        policy = None
        if mix_profile is not None:
            from .mix import MeasuredMix, profile_signature
            if not shared_prefix_pages:
                raise ValueError("the measured mixed-batch profile requires shared prefix pages")
            policy = MeasuredMix.load(mix_profile, profile_signature(engine.directory,engine.model),
                                      step_ms=mix_step_ms, first_ms=mix_first_ms)
        self.scheduler = Scheduler(engine, max_active, token_budget, self.max_context * max_active,
                                   prefix_cache_tokens, max_long_prefills=max_long_prefills, mix_policy=policy,
                                   protect_reused_prefixes=protect_reused_prefixes)
        self.pending = deque()
        self.jobs = {}
        self.wake = asyncio.Event()

    async def lifecycle(self, app):
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yzllm-model")
        task = asyncio.create_task(self.run(worker))
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            finally:
                await asyncio.to_thread(worker.shutdown)

    async def run(self, worker):
        loop = asyncio.get_running_loop()
        while True:
            if not self.pending and not self.scheduler:
                # The dispatch loops below bind the last job, including its prompt.
                job = None
                self.wake.clear()
                await self.wake.wait()
            while self.pending:
                job = self.pending.popleft()
                if not job.cancelled:
                    rid = self.scheduler.submit(job.ids, job.limit, job.ignore_eos, enqueued_at=job.enqueued_at)
                    self.jobs[rid] = job
            for rid, job in list(self.jobs.items()):
                if job.cancelled:
                    self.scheduler.cancel(rid)
                    del self.jobs[rid]
            if not self.scheduler:
                continue
            try:
                # Request handling stays live while a GPU step runs. Only this
                # coroutine changes scheduler membership, at step boundaries.
                events = await loop.run_in_executor(worker, self.scheduler.step)
            except Exception as exc:
                logging.exception("model step failed")
                for rid, job in self.jobs.items():
                    self.scheduler.cancel(rid)
                    job.output.put_nowait(RuntimeError(str(exc)))
                self.jobs.clear()
                continue
            for event in events:
                self.jobs[event.request_id].output.put_nowait(event)
                if event.finished:
                    del self.jobs[event.request_id]

    def parse(self, data):
        defaults = {"temperature": 0, "top_p": 1, "repetition_penalty": 1, "n": 1}
        allowed = set(defaults) | {"model", "prompt", "max_tokens", "ignore_eos", "stream", "stream_options"}
        if not isinstance(data, dict) or data.keys() - allowed:
            raise ValueError("provide a supported completion request")
        if any(data.get(k, v) != v for k, v in defaults.items()):
            raise ValueError("this endpoint supports greedy decoding with n=1")
        if data.get("model") != self.name:
            raise ValueError("unknown model")
        ids = data.get("prompt")
        if isinstance(ids, str):
            ids = self.engine.encode(ids, chat=False)
        vocab = self.engine.model.model.embed_tokens.num_embeddings
        if not isinstance(ids, list) or not ids or any(type(i) != int or not 0 <= i < vocab for i in ids):
            raise ValueError("expected a nonempty string or a list of valid token IDs")
        limit = data.get("max_tokens", 32)
        if type(limit) != int or limit < 1 or len(ids) + limit > self.max_context:
            raise ValueError(f"invalid output budget or request exceeds {self.max_context} tokens")
        for key in ("ignore_eos", "stream"):
            if key in data and type(data[key]) is not bool:
                raise ValueError(f"{key} must be a boolean")
        opts = data.get("stream_options", {})
        if not isinstance(opts, dict) or opts.keys() - {"include_usage"} or type(opts.get("include_usage", False)) != bool:
            raise ValueError("stream_options supports a boolean include_usage")
        return Job(ids, limit, data.get("ignore_eos", False))

    async def models(self, request):
        return web.json_response({"object": "list", "data": [{"id": self.name, "object": "model"}]})

    async def complete(self, request):
        try:
            data = await request.json()
            job = self.parse(data)
        except (ValueError, TypeError) as exc:
            return web.json_response({"error": {"message": str(exc)}}, status=400)
        base = dict(id="cmpl-" + uuid4().hex, object="text_completion", model=self.name, created=int(time.time()))
        stream = None
        if data.get("stream", False):
            stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await stream.prepare(request)

        async def emit(choices, **extra):
            body = dict(base, choices=choices, **extra)
            await stream.write(b"data: " + json.dumps(body, ensure_ascii=False).encode() + b"\n\n")

        decoder = DecodeStream(skip_special_tokens=True)
        output = []
        emitted_chars = 0
        if self.queue_timings or self.scheduler.mix_policy is not None:
            job.enqueued_at = time.perf_counter()
        self.pending.append(job)
        self.wake.set()
        try:
            while True:
                event = await job.output.get()
                if isinstance(event, Exception):
                    if stream is None:
                        return web.json_response({"error": {"message": str(event)}}, status=500)
                    await emit([], error={"message": str(event)})
                    await stream.write_eof()
                    return stream
                output.append(event.token)
                reason = None
                if event.finished:
                    reason = "stop" if not job.ignore_eos and event.token in self.engine.stop_ids else "length"
                if stream is not None:
                    if event.finished:
                        # Flush bytes buffered by the incremental UTF-8 decoder.
                        piece = self.engine.tokenizer.decode(output, skip_special_tokens=True)[emitted_chars:]
                    else:
                        piece = decoder.step(self.engine.tokenizer.backend_tokenizer, event.token) or ""
                    emitted_chars += len(piece)
                    await emit([dict(index=0, text=piece, finish_reason=reason)])
                if event.finished:
                    break
            usage = dict(prompt_tokens=len(job.ids), completion_tokens=len(output),
                         total_tokens=len(job.ids) + len(output), prompt_tokens_details={"cached_tokens": event.cached_tokens})
            timing = {"metrics": {"queue_time_ms": event.queue_ms}} if self.queue_timings else {}
            if stream is None:
                text = self.engine.tokenizer.decode(output, skip_special_tokens=True)
                return web.json_response(dict(base, choices=[dict(index=0, text=text, finish_reason=reason)], usage=usage, **timing))
            if data.get("stream_options", {}).get("include_usage"):
                await emit([], usage=usage, **timing)
            await stream.write(b"data: [DONE]\n\n")
            await stream.write_eof()
            return stream
        finally:
            job.cancelled = True


def make_app(service):
    app = web.Application()
    app.cleanup_ctx.append(service.lifecycle)
    app.router.add_get("/v1/models", service.models)
    app.router.add_post("/v1/completions", service.complete)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cpu or cuda:0")
    parser.add_argument("--served-model-name", default="yzllm")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-context", type=int, default=8704)
    parser.add_argument("--max-active", type=int, default=16)
    parser.add_argument("--token-budget", type=int, default=2048)
    parser.add_argument("--prefix-cache-tokens", type=int, default=0, help="capacity for complete reusable prompt blocks")
    parser.add_argument("--protect-reused-prefixes", action="store_true",
                        help="protect reused prefix pages in up to one quarter of the prefix cache")
    parser.add_argument("--queue-timings", action="store_true", help="include enqueue-to-admission time with usage")
    parser.add_argument("--max-long-prefills", type=int,
                        help="limit simultaneous prefills that start with more than one step of uncached input")
    parser.add_argument("--paged-kv", action="store_true", help="batch mixed prefills with paged BF16 KV")
    parser.add_argument("--rms512", action="store_true", help="use fused RMSNorm on 512 by 3584 BF16 prefill tiles")
    parser.add_argument("--shared-prefix-pages", action="store_true", help="share complete 256-token KV pages by reference")
    parser.add_argument("--mix-profile", help="timings generated by bench.calibrate_mix for this model and GPU")
    parser.add_argument("--mix-step-ms", type=float, default=50)
    parser.add_argument("--mix-first-ms", type=float, default=1000)
    args = parser.parse_args()
    engine = Engine(args.model, device=args.device)
    if args.rms512:
        engine.model.enable_rms512()
    service = Service(engine, args.served_model_name, args.max_context, args.max_active,
                      args.token_budget, args.prefix_cache_tokens, queue_timings=args.queue_timings,
                      max_long_prefills=args.max_long_prefills, paged_kv=args.paged_kv,
                      shared_prefix_pages=args.shared_prefix_pages, mix_profile=args.mix_profile,
                      mix_step_ms=args.mix_step_ms, mix_first_ms=args.mix_first_ms,
                      protect_reused_prefixes=args.protect_reused_prefixes)
    web.run_app(make_app(service), host="127.0.0.1", port=args.port, handler_cancellation=True)
