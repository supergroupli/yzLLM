"""Verify page identity, lifetime, isolation and whole-model logits on warm requests."""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from yzllm.model import Qwen2, Span
from yzllm.paged import PagedKV
from yzllm.prefix import PrefixCache
from yzllm.scheduler import Scheduler


def cpu_storage(model, slots, capacity, cache_tokens):
    pool = object.__new__(PagedKV)
    pool._init_storage(model, slots, capacity, cache_tokens)
    return pool


def check_lifetime():
    stub = SimpleNamespace(device=torch.device("cpu"), kv_heads=1, width=1,
                           lm_head=SimpleNamespace(weight=torch.empty(1)), model=SimpleNamespace(layers=[0]))
    pool = cpu_storage(stub, 4, 1024, 512)
    index = PrefixCache(512, page_pool=pool)
    total = len(pool.free_pages)
    prompt = tuple(range(512))

    def write(cache, count, value):
        pool.plan([Span(cache, slice(0,count), None)])
        for bank in pool.bank[0]:
            bank.flatten(0,1).index_fill_(0, pool.positions, value)
        cache.length += count

    base = pool.allocate(1024)
    write(base, 512, 5)
    index.publish(prompt, base)
    physical = [p.index for p in base.pages]
    del base
    left, right = pool.allocate(1024), pool.allocate(1024)
    for req in (left, right):
        assert index.restore(prompt+(9,), req) == 512 and [p.index for p in req.pages] == physical
    assert len(pool.free_pages) == total-2
    write(left,257,7)
    write(right,1,11)
    assert left.pages[2] is not right.pages[2] and left.pages[0] is right.pages[0]
    assert all(torch.all(pool.bank[:,:,i] == 5) for i in physical)
    assert torch.all(pool.bank[:,:,right.pages[2].index,0] == 11)
    assert torch.all(pool.bank[:,:,left.pages[2].index] == 7)
    exact = pool.allocate(1024)
    assert index.restore(prompt, exact) == 256
    del exact, req
    replacement = pool.allocate(1024)
    write(replacement,512,13)
    index.publish(tuple(reversed(prompt)), replacement)
    del replacement, left
    miss = pool.allocate(1024)
    assert index.restore(prompt+(9,), miss) == 0
    assert set(physical).isdisjoint(pool.free_pages)
    del right, miss
    assert set(physical) <= set(pool.free_pages)
    assert len(pool.free_pages) == total-2 and len(pool.free)==4
    del index
    gc.collect()
    assert len(set(pool.free_pages)) == len(pool.free_pages) == total


def reference_attention(q, keys, values, max_q, qptr, max_k, *, seqused_k, block_table, causal, fa_version):
    """Read physical page IDs on CPU, with independent right-aligned causal masks."""
    out = []
    for i, end in enumerate(seqused_k.tolist()):
        a,b = qptr[i:i+2].tolist()
        pages = block_table[i,:(end+keys.shape[1]-1)//keys.shape[1]].long()
        k,v = [bank[pages].flatten(0,1)[:end].transpose(0,1)[None] for bank in (keys,values)]
        mask = torch.arange(end)[None,:] <= torch.arange(end-(b-a),end)[:,None]
        result = F.scaled_dot_product_attention(q[a:b].transpose(0,1)[None],k,v,attn_mask=mask,enable_gqa=True)
        out.append(result[0].transpose(0,1))
    return torch.cat(out)


@torch.inference_mode()
def check_model(path, device, seed):
    dtype = torch.bfloat16 if device=="cuda" else torch.float32
    rng = torch.Generator().manual_seed(seed)
    prefix = torch.randint(1000,20000,(1,2048),generator=rng).to(device)
    tails = [torch.randint(1000,20000,(1,n),generator=rng).to(device) for n in (1,7,257)]
    ref = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=dtype,
                                               attn_implementation="sdpa").eval().to(device)
    past = ref(prefix,use_cache=True,logits_to_keep=1).past_key_values
    expected, teachers = [], []
    for tail in tails:
        first = ref(tail,past_key_values=past,use_cache=True,logits_to_keep=1).logits[0,-1]
        teacher = first.argmax().reshape(1,1)
        second = ref(teacher,past_key_values=past,use_cache=True,logits_to_keep=1).logits[0,-1]
        expected.append(torch.stack((first,second)).float().cpu())
        teachers.append(teacher)
        past.crop(-tail.shape[1]-1)
    del ref,past
    gc.collect()
    if device=="cuda":
        torch.cuda.empty_cache()
    model = Qwen2.load(path,device=device,dtype=dtype)
    if device=="cuda":
        model.enable_paged(4,2560,shared_prefix_tokens=2048)
    else:
        model.paged = cpu_storage(model,4,2560,2048)
    pool = model.paged
    pool.bank.fill_(float("nan"))
    prefix_ids = tuple(prefix[0].tolist())
    base = model.new_cache(2048)
    for part in prefix.split(512,dim=1):
        model(part,base)
    index = PrefixCache(2048,page_pool=pool)
    index.publish(prefix_ids,base)
    pages = [p.index for p in base.pages]
    del base
    requests = [model.new_cache(2560) for _ in tails]
    free_before = len(pool.free_pages)
    for c,tail in zip(requests,tails):
        assert index.restore(prefix_ids+tuple(tail[0].tolist()),c)==2048
        assert [p.index for p in c.pages]==pages
    assert len(pool.free_pages)==free_before
    first = model.forward_many(list(zip(tails,requests))).float().cpu()
    second = model.forward_many(list(zip(teachers,requests))).float().cpu()
    actual,target = torch.stack((first,second),dim=1),torch.stack(expected)
    differences = (actual-target).abs()
    hits = (actual.argmax(-1)==target.argmax(-1)).tolist()
    del requests,c
    scheduler = Scheduler(SimpleNamespace(model=model,stop_ids=set()),max_active=4,token_budget=512,
                          max_live_tokens=10240,prefix_cache_tokens=2048)
    scheduler.prefix_cache = index
    ids = [scheduler.submit(prefix_ids+tuple(tail[0].tolist()),2,ignore_eos=True) for tail in tails[:2]]
    start = scheduler.step()
    assert {o.request_id for o in start} == set(ids) and all(o.cached_tokens==2048 for o in start)
    assert scheduler.cancel(ids[0])
    survivor = [o.token for o in start if o.request_id==ids[1]]
    while scheduler:
        step = scheduler.step()
        assert all(o.request_id==ids[1] for o in step)
        survivor.extend(o.token for o in step)
    assert len(survivor)==2
    survivor_hits = [actual==reference for actual,reference in zip(survivor,expected[1].argmax(-1).tolist())]
    assert len(pool.free)==4 and len(pool.free_pages)==pool.bank.shape[2]-8
    maximum,mean = differences.max().item(),differences.mean(-1).max().item()
    passed = all(survivor_hits) and all(all(row) for row in hits) and maximum <= (.75 if device=="cuda" else .005) and mean <= (.10 if device=="cuda" else .001)
    return dict(passed=passed,model=str(path),device=device,seed=seed,top1=hits,max_abs=maximum,
                worst_mean_abs=mean,physical_prefix_pages=pages,hit_tokens=2048,
                new_pages_on_restore=0,cancelled_branch_reclaimed=True,survivor_top1=survivor_hits)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--seed",type=int,default=622399)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    check_lifetime()
    if args.model:
        if args.device=="cpu":
            with patch("yzllm.paged.flash_attn_varlen_func",reference_attention):
                report=check_model(args.model,args.device,args.seed)
        else:
            report=check_model(args.model,args.device,args.seed)
        if args.out:
            args.out.write_text(json.dumps(report,indent=2)+"\n")
        print(report)
        raise SystemExit(0 if report["passed"] else 1)
    print("Shared prefix lifetime, eviction, isolation and page reuse passed.")
