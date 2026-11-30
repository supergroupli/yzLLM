"""Check exact prefix matching, snapshot ownership, eviction and model output."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from yzllm.engine import Engine
from yzllm.prefix import PrefixCache
from yzllm.scheduler import Scheduler


def check_blocks():
    cache = PrefixCache(6, block_size=2)
    values = torch.arange(12).reshape(1, 1, 6, 2)
    source = SimpleNamespace(length=4, data=values.clone())
    cache.publish((1, 2, 3, 4), source)
    source.data.zero_()
    target = SimpleNamespace(length=0, data=torch.empty_like(values))
    assert cache.restore((1, 2, 3, 4, 5), target) == 4
    assert torch.equal(target.data[..., :4, :], values[..., :4, :])
    target.data.zero_()
    target.length = 0
    assert cache.restore((1, 2, 3, 4), target) == 2
    assert torch.equal(target.data[..., :2, :], values[..., :2, :])
    target.length = 0
    assert cache.restore((1, 2, 33, 4, 5), target) == 2
    target.length = 0
    assert cache.restore((9, 2, 3, 4, 5), target) == 0
    for first in (1, 5, 1, 3, 7, 9, 11):
        prompt = (first, 2, 3, 4, 5, 6)
        cache.publish(prompt, SimpleNamespace(data=values, length=len(prompt)))
        target.length = 0
        assert cache.restore(prompt + (7,), target) == 6
        assert cache.size == 3 and torch.equal(target.data, values)
    # Reclaim an entire old cold branch before evicting a recently read prefix.
    cache = PrefixCache(10, block_size=2)
    complete = SimpleNamespace(data=values, length=6)
    cache.publish((1, 1, 2, 2, 3, 3), complete)
    cache.publish((4, 4, 5, 5), complete)
    target.length = 0
    assert cache.restore((4, 4, 5, 5, 7), target) == 4
    cache.publish((8, 8, 8, 8, 8, 8), complete)
    target.length = 0
    assert cache.restore((4, 4, 5, 5, 7), target) == 4


def generate(scheduler, prompt, count):
    scheduler.submit(prompt, count, ignore_eos=True)
    events = []
    while scheduler:
        events.extend(scheduler.step())
    return [e.token for e in events], events[-1].cached_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check_blocks()
    engine = Engine(args.model)
    prefix = (engine.encode("A document about GPU inference. ", chat=False) * 64)[:256]
    suffix = engine.encode("The main point is", chat=False)
    cold = Scheduler(engine, max_active=2, token_budget=128)
    warm = Scheduler(engine, max_active=2, token_budget=128, prefix_cache_tokens=512)
    _, first_hits = generate(warm, prefix, 1)
    expected, _ = generate(cold, prefix + suffix, 8)
    actual, hits = generate(warm, prefix + suffix, 8)
    exact_ref, _ = generate(cold, prefix, 4)
    exact, exact_hits = generate(warm, prefix, 4)
    passed = first_hits == 0 and hits == 256 and exact_hits == 128 and expected == actual and exact == exact_ref
    report = dict(model=str(args.model.resolve()), passed=passed, suffix_hit_tokens=hits,
                  exact_prompt_hit_tokens=exact_hits, generated=actual, reference=expected,
                  exact_greedy_match=exact == exact_ref, eviction_and_snapshot_ownership=True)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
