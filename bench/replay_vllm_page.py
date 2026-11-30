"""Replay saved real Q/K/V with the actual vLLM FA2 entry and a permuted page table."""
import argparse
import json
from pathlib import Path
import torch
from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

@torch.inference_mode()
def check(path):
    x=torch.load(path,map_location="cuda")
    q,k,v=(x[z] for z in ("q","k","v"))
    size=256
    pages=(len(k)+size-1)//size
    table=torch.arange(pages-1,-1,-1,device=q.device,dtype=torch.int32)[None].contiguous()
    banks=[]
    for dense in (k,v):
        buf=dense.new_full((pages,size,*dense.shape[1:]),float("nan"))
        pos=torch.arange(len(dense),device=q.device)
        buf[table[0,pos//size].long(),pos%size]=dense
        assert torch.equal(buf.index_select(0,table[0].long()).flatten(0,1)[:len(k)],dense)
        banks.append(buf)
    meta=lambda a: torch.tensor(a,device=q.device,dtype=torch.int32)
    got=flash_attn_varlen_func(q,*banks,len(q),meta([0,len(q)]),len(k),seqused_k=meta([len(k)]),
                               block_table=table,causal=True,fa_version=2).float()
    delta=(got-x["fp32"]).abs()
    assert torch.isfinite(delta).all()
    return dict(mean=delta.mean().item(),maximum=delta.max().item(),head_means=delta[0].mean(-1).tolist(),
                physical_pages=table[0].tolist(), native_mean=(x["native"].float()-x["fp32"]).abs().mean().item())

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(check(a.sample),indent=2)+"\n")
