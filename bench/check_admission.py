"""Regression for prefix-aware admission, cancellations and stale cache hits."""
from types import SimpleNamespace

import torch

from yzllm.prefix import PrefixCache
from yzllm.scheduler import Scheduler


class Model:
    device = torch.device("cpu")
    max_context = 64
    model = SimpleNamespace(embed_tokens=SimpleNamespace(num_embeddings=1000))

    def new_cache(self, capacity):
        return SimpleNamespace(length=0, data=torch.zeros(capacity, 1))

    def forward_many(self, items):
        for ids, cache in items:
            cache.length += ids.numel()
        return torch.ones(len(items), 1)


def setup(limit=64):
    model = Model()
    policy = SimpleNamespace(budgets=[16], plan=lambda batch, budget, now: [
        (rid, req, 1 if req.generated else len(req.prompt) - req.cache.length) for rid,req in batch])
    scheduler = Scheduler(SimpleNamespace(model=model,stop_ids=set()), max_active=1, token_budget=16,
                          max_live_tokens=64, mix_policy=policy)
    scheduler.prefix_cache = PrefixCache(limit,block_size=2)
    prefix = (1,2,3,4)
    value = SimpleNamespace(length=4,data=torch.zeros(4,1))
    scheduler.prefix_cache.publish(prefix,value)
    return scheduler, prefix, value


def main():
    s, prefix, value = setup()
    order = list(s.prefix_cache.recency)
    assert s.prefix_cache.fits_one_block(prefix + (5,6))
    assert not s.prefix_cache.fits_one_block(prefix + (5,6,7))
    assert list(s.prefix_cache.recency) == order
    long_a = s.submit((10,)*8,1)
    long_b = s.submit((11,)*8,1)
    dropped = s.submit(prefix+(8,),1)
    short_a = s.submit(prefix+(5,6),1)
    short_b = s.submit(prefix+(6,),1)
    assert s.cancel(dropped)
    assert [s.step()[0].request_id for _ in range(4)] == [short_a,long_a,short_b,long_b]
    assert not s and not s.short_waiters

    s, prefix, value = setup(limit=4)
    long_a = s.submit((10,)*8,1)
    stale = s.submit(prefix+(8,),1)
    s.prefix_cache.publish((21,22,23,24),value)
    assert not s.prefix_cache.fits_one_block(prefix+(8,))
    assert s.step()[0].request_id == long_a
    event, = s.step()
    assert event.request_id == stale and event.cached_tokens == 0

    s, prefix, _ = setup()
    head = s.submit((10,)*8,1)
    s.submit(prefix+(8,),30)
    assert s._next_waiter(head,10) == head
    assert s._next_waiter(head,40) != head
    print("FIFO bound, exact prefix boundary, cancellation, eviction and KV budget passed.")


if __name__ == "__main__":
    main()
