"""Exact token-block prefix matching with bounded immutable device snapshots."""

from collections import OrderedDict

import torch


class Node:
    def __init__(self, parent=None, tokens=(), kv=None):
        self.parent = parent
        self.tokens = tokens
        self.kv = kv
        self.children = {}


class PrefixCache:
    def __init__(self, capacity_tokens, block_size=128):
        if capacity_tokens < block_size or block_size < 1:
            raise ValueError("prefix capacity must hold at least one positive-size block")
        self.block_size = block_size
        self.limit = capacity_tokens // block_size
        self.root = Node()
        self.recency = OrderedDict()

    @property
    def size(self):
        return len(self.recency)

    def _touch(self, path):
        # An access to any descendant also uses all of its ancestors. Break
        # timestamp ties child-first, so the oldest block is always a leaf.
        for node in reversed(path):
            self.recency.move_to_end(node)

    def _match(self, tokens, blocks):
        node = self.root
        path = []
        for i in range(blocks):
            start = i * self.block_size
            child = node.children.get(tuple(tokens[start:start + self.block_size]))
            if child is None:
                break
            path.append(child)
            node = child
        self._touch(path)
        return path

    def restore(self, tokens, cache):
        if cache.length != 0:
            raise ValueError("restore expects an empty request cache")
        # Recompute at least the last prompt token to obtain next-token logits.
        blocks = min((len(tokens) - 1) // self.block_size, self.limit)
        for i, node in enumerate(self._match(tokens, blocks)):
            start, end = i * self.block_size, (i + 1) * self.block_size
            cache.data[..., start:end, :].copy_(node.kv)
            cache.length = end
        return cache.length

    def publish(self, tokens, cache):
        if cache.length < len(tokens):
            raise ValueError("publish expects a completed prompt")
        blocks = min(len(tokens) // self.block_size, self.limit)
        path = self._match(tokens, blocks)
        needed = blocks - len(path)
        if not needed:
            return
        for _ in range(max(0, self.size + needed - self.limit)):
            old, _ = self.recency.popitem(last=False)
            assert not old.children
            del old.parent.children[old.tokens]
        node = path[-1] if path else self.root
        try:
            for i in range(len(path), blocks):
                start, end = i * self.block_size, (i + 1) * self.block_size
                key = tuple(tokens[start:end])
                kv = cache.data[..., start:end, :].clone(memory_format=torch.contiguous_format)
                child = Node(node, key, kv)
                node.children[key] = child
                self.recency[child] = None
                path.append(child)
                node = child
        finally:
            self._touch(path)
