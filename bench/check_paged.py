"""Check mixed long contexts, page tails and slot reuse against Transformers."""
import argparse
import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from yzllm.model import Qwen2


@torch.inference_mode()
def check(path, backend, seed, decode_width=None):
    if decode_width is None:
        histories = [2048, 2053, 6144, 2047, 0]
        chunks = [1, 1, 254, 128, 128]
    else:
        offsets = (0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 126, 127, 128, 129)
        histories = [2047 + offset for offset in offsets[:decode_width]]
        chunks = [1] * decode_width
    rng = torch.Generator().manual_seed(seed)
    inputs = [torch.randint(1000, 20000, (1, h + n), generator=rng).cuda() for h, n in zip(histories, chunks)]
    ref = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                              attn_implementation="sdpa").eval().to("cuda")
    expected = []
    for ids, h in zip(inputs, histories):
        past = None
        if h:
            for part in ids[:, :h].split(2048, dim=1):
                past = ref(part, past_key_values=past, use_cache=True, logits_to_keep=1).past_key_values
        out = ref(ids[:, h:], past_key_values=past, use_cache=True, logits_to_keep=1)
        first = out.logits[0, -1].float().cpu()
        out = ref(first.argmax().reshape(1, 1).cuda(), past_key_values=out.past_key_values, use_cache=True,
                  logits_to_keep=1)
        expected.append((first, out.logits[0, -1].float().cpu()))
    del ref, past, out
    gc.collect()
    torch.cuda.empty_cache()
    model = Qwen2.load(path)
    if backend != "native":
        model.enable_paged(len(histories), 8192 if decode_width is None else max(histories) + 2)
    caches = [model.new_cache(h + n + 1) for h, n in zip(histories, chunks)]
    recycled = getattr(caches[1], "first_page", None)
    caches[1].data.fill_(float("nan"))
    caches[1] = None
    caches[1] = model.new_cache(histories[1] + chunks[1] + 1)
    assert getattr(caches[1], "first_page", None) == recycled
    if backend == "pool-only":
        # Use the same preallocated buffers with Torch attention as an ablation.
        model.paged = None
    for ids, h, cache in zip(inputs, histories, caches):
        if h:
            for piece in ids[:, :h].split(2048, dim=1):
                model(piece, cache)
    a = model.forward_many([(x[:, h:], cache) for x, h, cache in zip(inputs, histories, caches)]).float().cpu()
    b = model.forward_many([(row[0].argmax().reshape(1, 1).cuda(), cache)
                            for row, cache in zip(expected, caches)]).float().cpu()
    assert all(c.length == c.capacity for c in caches)
    if backend != "native":
        assert len(set(c.first_page for c in caches)) == len(caches)
    if decode_width is not None and backend == "paged":
        assert model.paged.steps == 2, "both decode steps must use paged attention"
    target = torch.stack([torch.stack(r) for r in expected])
    actual = torch.stack([a, b], dim=1)
    diff = (actual - target).abs()
    hits = int((actual.argmax(-1) == target.argmax(-1)).sum().item())
    checked = 2 * len(histories)
    worst, mean = diff.max().item(), diff.mean(-1).max().item()
    return dict(backend=backend, seed=seed, histories=histories, chunks=chunks, recycled_slot=backend != "native",
                top1=hits, checked=checked, maximum=worst, worst_mean=mean, per_position_mean=diff.mean(-1).tolist(),
                actual=actual.argmax(-1).tolist(), reference=target.argmax(-1).tolist(),
                passed=hits == checked and worst <= .75 and mean <= .10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--backend", choices=("native", "pool-only", "paged"), default="paged")
    p.add_argument("--seed", type=int, default=9527)
    p.add_argument("--decode-width", type=int, choices=(8, 16), help="check two decode steps on independently primed streams")
    args = p.parse_args()
    result = check(args.model, args.backend, args.seed, args.decode_width)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    raise SystemExit(0 if result["passed"] else 1)
