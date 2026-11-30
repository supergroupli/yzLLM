"""Check segmented prefix eviction on branching paths, oversized writes and changing hot sets."""
import random
from types import SimpleNamespace

import torch

from yzllm.prefix import PrefixCache


def write(index, path):
    data = torch.tensor(path).reshape(-1, 1)
    index.publish(path, SimpleNamespace(length=len(path), data=data))


def restore(index, path):
    data = torch.full((len(path) + 1, 1), -99)
    target = SimpleNamespace(length=0, data=data)
    count = index.restore((*path, -1), target)
    assert data[:count, 0].tolist() == list(path[:count])
    assert (data[count:] == -99).all()
    return count


def inspect(index):
    cold = {node: age for age, node in enumerate(index.recency)}
    hot = {node: age for age, node in enumerate(index.protected or {})}
    assert cold.keys().isdisjoint(hot)
    assert len(hot) <= index.protected_limit and len(cold) + len(hot) == index.size <= index.limit
    seen = set()
    pending = [index.root]
    while pending:
        parent = pending.pop()
        for tokens, child in parent.children.items():
            assert child.parent is parent and child.tokens == tokens and child not in seen
            if parent is not index.root:
                if child in hot:
                    assert parent in hot and hot[child] < hot[parent]
                elif parent in cold:
                    assert cold[child] < cold[parent]
            pending.append(child)
            seen.add(child)
    assert seen == cold.keys() | hot.keys()


def check():
    hot = (1, 2, 3, 4)
    cold = tuple(range(100, 132))
    new_hot = (5, 6, 7, 8)
    for enabled in (False, True):
        index = PrefixCache(16, block_size=1, protect_reused=enabled)
        write(index, hot)
        write(index, hot)
        assert not index.protected
        assert index.fits_one_block((*hot, -1)) and not index.protected
        assert restore(index, hot) == 4
        write(index, cold)
        assert restore(index, hot) == (4 if enabled else 0)
        assert restore(index, cold) == (12 if enabled else 16)
        inspect(index)
        write(index, new_hot)
        assert restore(index, new_hot) == 4
        for start in range(200, 300, 8):
            write(index, tuple(range(start, start + 8)))
        assert restore(index, new_hot) == (4 if enabled else 0)
        assert restore(index, hot) == 0
        inspect(index)

    rng = random.Random(622399)
    events = 0
    for limit in (1, 2, 3, 4, 7, 8, 16, 31, 64):
        index = PrefixCache(limit, block_size=1, protect_reused=True)
        popular = [(1,) * n for n in range(1, 5)]
        for _ in range(1500):
            stem = rng.choice(popular)
            continuation = tuple(rng.randrange(5) for _ in range(rng.randrange(2 * limit + 1)))
            path = stem + continuation
            if rng.randrange(3):
                write(index, path)
            else:
                restore(index, path)
            inspect(index)
            events += 1
    return events


if __name__ == "__main__":
    print(f"Protected prefix invariants passed across {check()} randomized events.")
