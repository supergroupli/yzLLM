"""Single-owner continuous batching. Requests may enter or leave between steps."""

from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import count
from time import perf_counter

import torch

from .model import KVCache
from .prefix import PrefixCache


@dataclass
class Request:
    prompt: tuple[int, ...]
    limit: int
    ignore_eos: bool = False
    generated: list[int] = field(default_factory=list)
    cache: KVCache | None = None
    cached_tokens: int = 0
    enqueued_at: float | None = None
    queue_ms: float | None = None
    first_output_at: float | None = None

    @property
    def capacity(self):
        return len(self.prompt) + self.limit - 1


@dataclass(frozen=True)
class Output:
    request_id: int
    token: int
    finished: bool
    cached_tokens: int
    queue_ms: float | None = None


class Scheduler:
    def __init__(self, engine, max_active=8, token_budget=1024, max_live_tokens=None, prefix_cache_tokens=0,
                 *, max_long_prefills=None, mix_policy=None, protect_reused_prefixes=False):
        self.model = engine.model
        self.stop_ids = engine.stop_ids
        self.max_active = max_active
        self.token_budget = token_budget
        self.max_live_tokens = self.model.max_context if max_live_tokens is None else max_live_tokens
        if max_active < 1 or token_budget < max_active or self.max_live_tokens < 1:
            raise ValueError("require 1 <= max_active <= token_budget and a positive KV token budget")
        if max_long_prefills is not None and max_long_prefills < 1:
            raise ValueError("max_long_prefills must be positive")
        self.max_long_prefills = max_long_prefills
        self.mix_policy = mix_policy
        if mix_policy is not None and token_budget > mix_policy.budgets[-1]:
            raise ValueError("token budget exceeds measured batch range")
        self.waiting = OrderedDict()
        self.short_waiters = {}
        self.allow_bypass = True
        self.active = {}
        self.ids = count()
        pool = getattr(self.model, "paged", None)
        shared_pool = pool if pool is not None and pool.shared else None
        self.prefix_cache = (PrefixCache(prefix_cache_tokens, page_pool=shared_pool, protect_reused=protect_reused_prefixes)
                             if prefix_cache_tokens else None)

    def __bool__(self):
        return bool(self.waiting or self.active)

    def submit(self, prompt, max_new_tokens, ignore_eos=False, *, enqueued_at=None):
        prompt = tuple(prompt)
        if not prompt or max_new_tokens < 1:
            raise ValueError("request needs input tokens and a positive output budget")
        if min(prompt) < 0 or max(prompt) >= self.model.model.embed_tokens.num_embeddings:
            raise ValueError("prompt token ID outside model vocabulary")
        if self.mix_policy is not None and enqueued_at is None:
            enqueued_at = perf_counter()
        req = Request(prompt, max_new_tokens, ignore_eos, enqueued_at=enqueued_at)
        if req.capacity + 1 > self.model.max_context or req.capacity > self.max_live_tokens:
            raise ValueError("request exceeds the context limit or live KV budget")
        rid = next(self.ids)
        self.waiting[rid] = req
        if self.mix_policy is not None and self.prefix_cache is not None and self.prefix_cache.fits_one_block(prompt):
            self.short_waiters[rid] = None
        return rid

    def cancel(self, rid):
        if rid in self.active:
            del self.active[rid]
            return True
        self.short_waiters.pop(rid, None)
        return self.waiting.pop(rid, None) is not None

    def _next_waiter(self, oldest, room):
        # Between admissions of FIFO heads, at most one short prefill can pass.
        # Only recheck a shortlisted request: its shared pages may have been evicted.
        while self.allow_bypass and self.short_waiters:
            rid = next(iter(self.short_waiters))
            if rid == oldest:
                break
            req = self.waiting[rid]
            if not self.prefix_cache.fits_one_block(req.prompt):
                del self.short_waiters[rid]
                continue
            if req.capacity <= room:
                return rid
            break
        return oldest

    def _batch(self):
        batch = list(self.active.items())
        if self.max_long_prefills is None or len(batch) <= self.max_long_prefills:
            return batch
        # Use original uncached length so a partially served long prompt keeps
        # its slot until the first output. Insertion order gives older work priority.
        slots = self.max_long_prefills
        selected = []
        for rid, req in batch:
            if not req.generated and len(req.prompt) - req.cached_tokens > self.token_budget:
                if not slots:
                    continue
                slots -= 1
            selected.append((rid, req))
        return selected

    def _plan(self):
        batch = self._batch()
        if self.mix_policy is not None:
            return self.mix_policy.plan(batch, self.token_budget, perf_counter())
        prefills = sum(not req.generated for _,req in batch)
        available = self.token_budget - (len(batch)-prefills)
        plan = []
        for rid,req in batch:
            count = 1
            if not req.generated:
                count = min(len(req.prompt)-req.cache.length, available//prefills)
                available -= count
                prefills -= 1
            plan.append((rid,req,count))
        return plan

    @torch.inference_mode()
    def step(self):
        reserved = sum(req.capacity for req in self.active.values())
        while self.waiting and len(self.active) < self.max_active:
            oldest = next(iter(self.waiting))
            rid = self._next_waiter(oldest, self.max_live_tokens - reserved)
            req = self.waiting[rid]
            if reserved + req.capacity > self.max_live_tokens:
                break
            if req.enqueued_at is not None:
                req.queue_ms = (perf_counter() - req.enqueued_at) * 1000
            req.cache = self.model.new_cache(req.capacity)
            if self.prefix_cache is not None:
                req.cached_tokens = self.prefix_cache.restore(req.prompt, req.cache)
            self.active[rid] = self.waiting.pop(rid)
            self.short_waiters.pop(rid, None)
            self.allow_bypass = rid == oldest
            reserved += req.capacity
        if not self.active:
            return []

        batch = self._plan()
        items = []
        for _, req, count in batch:
            if req.generated:
                tokens = req.generated[-1:]
            else:
                start = req.cache.length
                tokens = req.prompt[start:start + count]
            ids = torch.tensor([tokens], dtype=torch.long, device=self.model.device)
            items.append((ids, req.cache))
        logits = self.model.forward_many(items)
        next_tokens = logits.argmax(-1).tolist()
        outputs = []
        for (rid, req, _), token in zip(batch, next_tokens, strict=True):
            if req.cache.length < len(req.prompt):
                continue
            if not req.generated and self.prefix_cache is not None:
                self.prefix_cache.publish(req.prompt, req.cache)
            if not req.generated and self.mix_policy is not None:
                req.first_output_at = perf_counter()
            req.generated.append(token)
            done = len(req.generated) == req.limit or (not req.ignore_eos and token in self.stop_ids)
            outputs.append(Output(rid, token, done, req.cached_tokens, req.queue_ms))
            if done:
                del self.active[rid]
        return outputs
