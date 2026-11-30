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
    def __init__(self, engine, max_active=8, token_budget=1024, max_live_tokens=None, prefix_cache_tokens=0):
        self.model = engine.model
        self.stop_ids = engine.stop_ids
        self.max_active = max_active
        self.token_budget = token_budget
        self.max_live_tokens = self.model.max_context if max_live_tokens is None else max_live_tokens
        if max_active < 1 or token_budget < max_active or self.max_live_tokens < 1:
            raise ValueError("require 1 <= max_active <= token_budget and a positive KV token budget")
        self.waiting = OrderedDict()
        self.active = {}
        self.ids = count()
        self.prefix_cache = PrefixCache(prefix_cache_tokens) if prefix_cache_tokens else None

    def __bool__(self):
        return bool(self.waiting or self.active)

    def submit(self, prompt, max_new_tokens, ignore_eos=False, *, enqueued_at=None):
        prompt = tuple(prompt)
        if not prompt or max_new_tokens < 1:
            raise ValueError("request needs input tokens and a positive output budget")
        if min(prompt) < 0 or max(prompt) >= self.model.model.embed_tokens.num_embeddings:
            raise ValueError("prompt token ID outside model vocabulary")
        req = Request(prompt, max_new_tokens, ignore_eos, enqueued_at=enqueued_at)
        if req.capacity + 1 > self.model.max_context or req.capacity > self.max_live_tokens:
            raise ValueError("request exceeds the context limit or live KV budget")
        rid = next(self.ids)
        self.waiting[rid] = req
        return rid

    def cancel(self, rid):
        if rid in self.active:
            del self.active[rid]
            return True
        return self.waiting.pop(rid, None) is not None

    @torch.inference_mode()
    def step(self):
        reserved = sum(req.capacity for req in self.active.values())
        while self.waiting and len(self.active) < self.max_active:
            rid, req = next(iter(self.waiting.items()))
            if reserved + req.capacity > self.max_live_tokens:
                break
            if req.enqueued_at is not None:
                req.queue_ms = (perf_counter() - req.enqueued_at) * 1000
            req.cache = self.model.new_cache(req.capacity)
            if self.prefix_cache is not None:
                req.cached_tokens = self.prefix_cache.restore(req.prompt, req.cache)
            self.active[rid] = self.waiting.pop(rid)
            reserved += req.capacity
        if not self.active:
            return []

        # Each decode uses one token. Divide the balance among active prefills,
        # guaranteeing every admitted request advances on each iteration.
        prefills = sum(not req.generated for req in self.active.values())
        available = self.token_budget - (len(self.active) - prefills)
        items = []
        for req in self.active.values():
            if req.generated:
                tokens = req.generated[-1:]
            else:
                start = req.cache.length
                tokens = req.prompt[start:start + available // prefills]
                available -= len(tokens)
                prefills -= 1
            ids = torch.tensor([tokens], dtype=torch.long, device=self.model.device)
            items.append((ids, req.cache))
        logits = self.model.forward_many(items)
        next_tokens = logits.argmax(-1).tolist()
        outputs = []
        for (rid, req), token in zip(list(self.active.items()), next_tokens, strict=True):
            if req.cache.length < len(req.prompt):
                continue
            if not req.generated and self.prefix_cache is not None:
                self.prefix_cache.publish(req.prompt, req.cache)
            req.generated.append(token)
            done = len(req.generated) == req.limit or (not req.ignore_eos and token in self.stop_ids)
            outputs.append(Output(rid, token, done, req.cached_tokens, req.queue_ms))
            if done:
                del self.active[rid]
        return outputs
