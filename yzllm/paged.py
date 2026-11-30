"""Paged causal attention with private writes and optional immutable prefix pages."""
from itertools import accumulate
import weakref

import torch
try:
    from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func
except ModuleNotFoundError as exc:
    if exc.name != "vllm":
        raise
    flash_attn_varlen_func = None

from .model import KVCache


class Page:
    __slots__ = ("index", "__weakref__")

    def __init__(self, free_pages):
        self.index = free_pages.pop()
        # Both the prefix index and active requests can own the same page.
        weakref.finalize(self, free_pages.append, self.index)


class PageTable:
    def __init__(self, pool, capacity):
        self.pool = pool
        self.capacity = capacity
        self.length = 0
        self.pages = []


class PagedKV:
    page_size = 256
    shared = False

    def __init__(self, model, slots, max_context, *, shared_prefix_tokens=None):
        if model.device.type != "cuda" or model.lm_head.weight.dtype != torch.bfloat16:
            raise ValueError("paged attention requires CUDA and BF16 weights")
        if flash_attn_varlen_func is None:
            raise RuntimeError("install yzllm[paged] for the CUDA paged-attention backend")
        if shared_prefix_tokens is not None:
            from .rotary_kv import rotate_store
            self._rotate_store = rotate_store
        self._init_storage(model, slots, max_context, shared_prefix_tokens)

    def _init_storage(self, model, slots, max_context, shared_prefix_tokens):
        self.device = model.device
        dtype = model.lm_head.weight.dtype
        self.kv_heads = model.kv_heads
        self.dim = model.width
        self.pages_per_slot = (max_context + self.page_size - 1) // self.page_size
        self.max_context = max_context
        self.steps = 0
        self.free = list(reversed(range(slots)))
        self.shared = shared_prefix_tokens is not None
        count = slots * self.pages_per_slot
        if self.shared:
            count += shared_prefix_tokens // self.page_size
            self.free_pages = list(reversed(range(count)))
        else:
            self.page_table = torch.arange(count, dtype=torch.int32, device=self.device).reshape(slots, -1)
        self.bank = torch.empty(len(model.model.layers), 2, count, self.page_size,
                                self.kv_heads, self.dim, dtype=dtype, device=self.device)

    def allocate(self, capacity):
        if capacity > self.max_context or not self.free:
            raise ValueError("no suitable free paged KV slot")
        slot = self.free[-1]
        if self.shared:
            cache = PageTable(self, capacity)
        else:
            page = slot * self.pages_per_slot
            view = self.bank[:, :, page:page + self.pages_per_slot].flatten(2, 3)[:, :, :capacity]
            cache = KVCache(len(self.bank), self.kv_heads, capacity, self.dim, self.device, self.bank.dtype,
                            storage=view.transpose(2, 3).unsqueeze(2))
            cache.first_page = page
        self.free.pop()
        weakref.finalize(cache, self.free.append, slot)
        return cache

    def plan(self, spans):
        lengths = [s.packed.stop - s.packed.start for s in spans]
        ends = [s.cache.length + n for s, n in zip(spans, lengths)]
        self.qptr = torch.tensor([0, *accumulate(lengths)], device=self.device, dtype=torch.int32)
        self.steps += 1
        self.ends = torch.tensor(ends, device=self.device, dtype=torch.int32)
        self.max_q, self.max_k = max(lengths), max(ends)
        self.single_pages = None
        if self.shared:
            width = (self.max_k + self.page_size - 1) // self.page_size
            rows, positions = [], []
            for span, end in zip(spans, ends):
                cache = span.cache
                count = (end + self.page_size - 1) // self.page_size
                needed = count - len(cache.pages)
                if cache.pool is not self or needed > len(self.free_pages):
                    raise RuntimeError("invalid KV pool or exhausted page budget")
                cache.pages.extend(Page(self.free_pages) for _ in range(needed))
                ids = [page.index for page in cache.pages[:count]]
                rows.append(ids + [0] * (width - count))
                pos = cache.length
                while pos < end:
                    logical, offset = divmod(pos, self.page_size)
                    take = min(end - pos, self.page_size - offset)
                    first = ids[logical] * self.page_size + offset
                    positions.extend(range(first, first + take))
                    pos += take
            self.table = torch.tensor(rows, device=self.device, dtype=torch.int32)
            if len(rows) == 1 and self.device.type == "cuda":
                ids = rows[0]
                if all(page == ids[0] + i for i, page in enumerate(ids)):
                    self.single_pages = slice(ids[0], ids[0] + len(ids))
                else:
                    self.single_pages = self.table[0]
        else:
            slots = torch.tensor([s.cache.first_page // self.pages_per_slot for s in spans], device=self.device)
            self.table = self.page_table.index_select(0, slots)
            positions = [s.cache.first_page * self.page_size + p for s, end in zip(spans, ends)
                         for p in range(s.cache.length, end)]
        self.positions = torch.tensor(positions, device=self.device, dtype=torch.long)

    def store(self, layer, q, k, v, *, rotary=None):
        keys, values = self.bank[layer].unbind()
        if rotary is None:
            keys.flatten(0, 1).index_copy_(0, self.positions, k)
            values.flatten(0, 1).index_copy_(0, self.positions, v)
        else:
            self._rotate_store(q, k, v, *rotary, self.positions, keys, values)
        return keys, values

    def single_kv(self, bank):
        pages = self.single_pages
        view = bank[pages] if isinstance(pages, slice) else bank.index_select(0, pages)
        return view.flatten(0, 1)[:self.max_k].transpose(0, 1).unsqueeze(0)

    def attend(self, q, keys, values):
        return flash_attn_varlen_func(q, keys, values, self.max_q, self.qptr, self.max_k,
                                      seqused_k=self.ends, block_table=self.table, causal=True, fa_version=2)
