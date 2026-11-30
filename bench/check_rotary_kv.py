"""Check bit patterns and untouched physical rows against the eager CUDA path."""
import argparse
import json
from pathlib import Path

import torch

from yzllm.model import rotate
from yzllm.rotary_kv import rotate_store


@torch.inference_mode()
def check():
    rng = torch.Generator(device="cuda").manual_seed(42949)
    results = []
    for tokens, heads, kv_heads, dim in [(1,28,4,128),(7,12,3,64),(31,8,2,96),
                                         (512,28,4,128),(2048,28,4,128)]:
        def random(shape):
            return torch.randn(shape,device="cuda",dtype=torch.bfloat16,generator=rng)
        q, k, v = [random((tokens,h,dim)) for h in (heads,kv_heads,kv_heads)]
        positions = random((tokens,dim//2)).float()
        angles = torch.cat((positions,positions),dim=1)
        cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
        expected_q = rotate(q.transpose(0,1),cos,sin).transpose(0,1)
        expected_k = rotate(k.transpose(0,1),cos,sin).transpose(0,1)
        pages = (tokens+255)//256+2
        slots = torch.randperm(pages*256,device="cuda",generator=rng)[:tokens]
        keys = torch.full((pages,256,kv_heads,dim),-123.5,device="cuda",dtype=q.dtype)
        values = torch.full_like(keys,45.5)
        target_k, target_v = keys.clone(), values.clone()
        target_k.flatten(0,1).index_copy_(0,slots,expected_k)
        target_v.flatten(0,1).index_copy_(0,slots,v)
        rotate_store(q,k,v,cos,sin,slots,keys,values)
        for actual,target in ((q,expected_q),(keys,target_k),(values,target_v)):
            assert torch.equal(actual.view(torch.int16),target.view(torch.int16)), (tokens,heads,kv_heads,dim)
        results.append([tokens,heads,kv_heads,dim])
    return dict(passed=True,shapes=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(check(),indent=2)+"\n")
