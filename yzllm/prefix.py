"""Exact prefix index holding immutable physical pages or dense KV snapshots."""

from collections import OrderedDict

import torch


class Node:
    def __init__(self, parent=None, tokens=(), kv=None):
        self.parent = parent
        self.tokens = tokens
        self.kv = kv
        self.children = {}


class PrefixCache:
    def __init__(self, capacity_tokens, block_size=128, *, page_pool=None, protect_reused=False):
        self.page_pool = page_pool
        if page_pool is not None:
            block_size = page_pool.page_size
        if capacity_tokens < block_size or block_size < 1:
            raise ValueError("prefix capacity must hold at least one positive-size block")
        self.block_size = block_size
        self.limit = capacity_tokens // block_size
        self.root = Node()
        self.recency = OrderedDict()
        self.protected_limit = self.limit // 4 if protect_reused else 0
        self.protected = OrderedDict() if self.protected_limit else None

    @property
    def size(self):
        return len(self.recency) + (len(self.protected) if self.protected is not None else 0)

    def _touch(self, path, *, reuse=False):
        # An access to any descendant also uses all of its ancestors. Break
        # timestamp ties child-first, so the oldest block is always a leaf.
        if self.protected is None:
            for node in reversed(path):
                self.recency.move_to_end(node)
            return
        for node in reversed(path):
            if node in self.protected:
                self.protected.move_to_end(node)
            elif reuse:
                del self.recency[node]
                self.protected[node] = None
            else:
                self.recency.move_to_end(node)
        # The oldest protected node is a leaf of the protected subtree.
        # Its probationary children remain older than their demoted parent.
        while len(self.protected) > self.protected_limit:
            node, _ = self.protected.popitem(last=False)
            self.recency[node] = None

    def _match(self, tokens, blocks, *, touch=True, reuse=False):
        node = self.root
        path = []
        for i in range(blocks):
            start = i * self.block_size
            child = node.children.get(tuple(tokens[start:start + self.block_size]))
            if child is None:
                break
            path.append(child)
            node = child
        if touch:
            self._touch(path, reuse=reuse)
        return path

    def fits_one_block(self, tokens):
        """Whether a restore now would leave at most one block to compute."""
        needed = (len(tokens) - 1) // self.block_size
        return needed <= self.limit and len(self._match(tokens, needed, touch=False)) == needed

    def restore(self, tokens, cache):
        if cache.length != 0:
            raise ValueError("restore expects an empty request cache")
        # Recompute at least the last prompt token to obtain next-token logits.
        blocks = min((len(tokens) - 1) // self.block_size, self.limit)
        path = self._match(tokens, blocks, reuse=True)
        if self.page_pool is not None:
            if cache.pool is not self.page_pool or cache.pages or len(path) * self.block_size > cache.capacity:
                raise ValueError("incompatible destination page table")
            cache.pages.extend(node.kv for node in path)
            cache.length = len(path) * self.block_size
            return cache.length
        for i, node in enumerate(path):
            start, end = i * self.block_size, (i + 1) * self.block_size
            cache.data[..., start:end, :].copy_(node.kv)
            cache.length = end
        return cache.length

    def publish(self, tokens, cache):
        if cache.length < len(tokens):
            raise ValueError("publish expects a completed prompt")
        if self.page_pool is not None and cache.pool is not self.page_pool:
            raise ValueError("prefix pages belong to a different pool")
        blocks = min(len(tokens) // self.block_size, self.limit)
        path = self._match(tokens, blocks)
        needed = blocks - len(path)
        if not needed:
            return
        if self.protected:
            # A single cold publication may exceed all unprotected capacity.
            # Keep the longest connected prefix that fits alongside other hot paths.
            other_protected = len(self.protected) - sum(node in self.protected for node in path)
            blocks = min(blocks, self.limit - other_protected)
            needed = blocks - len(path)
        for _ in range(max(0, self.size + needed - self.limit)):
            old, _ = self.recency.popitem(last=False)
            assert not old.children
            del old.parent.children[old.tokens]
        node = path[-1] if path else self.root
        try:
            for i in range(len(path), blocks):
                start, end = i * self.block_size, (i + 1) * self.block_size
                key = tuple(tokens[start:end])
                kv = (cache.pages[i] if self.page_pool is not None else
                      cache.data[..., start:end, :].clone(memory_format=torch.contiguous_format))
                child = Node(node, key, kv)
                node.children[key] = child
                self.recency[child] = None
                path.append(child)
                node = child
        finally:
            self._touch(path)
