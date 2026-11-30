"""Compare every next-token logit with the local Transformers reference."""

import argparse
import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from yzllm.model import Qwen2


def reference_steps(reference, prompt, chunk, steps, device, teacher=None):
    past = None
    for part in torch.tensor([prompt], device=device).split(chunk, dim=1):
        out = reference(part, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
    rows = []
    for i in range(steps):
        logits = out.logits[:, -1].float().cpu()
        rows.append(logits)
        if i + 1 < steps:
            target = teacher[i] if teacher is not None else logits
            out = reference(target.argmax(-1, keepdim=True).to(device), past_key_values=past,
                            use_cache=True, logits_to_keep=1)
            past = out.past_key_values
    return rows


@torch.inference_mode()
def verify(path, device, dtype, steps, long_prefill=False):
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompts = {
        "raw": tokenizer.encode("The capital of France is", add_special_tokens=False),
        "chat": tokenizer.apply_chat_template(
            [{"role": "user", "content": "请用一句话解释推理。"}], tokenize=True,
            add_generation_prompt=True, return_dict=False),
        "longer": tokenizer.encode("A short example of key value caching. " * 23, add_special_tokens=False),
    }
    if long_prefill:
        rng = torch.Generator().manual_seed(243)
        prompts["continued"] = torch.randint(1000, 20000, (6144 + 512,), generator=rng).tolist()
    reference = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    expected = {}
    for name, prompt in prompts.items():
        whole = reference_steps(reference, prompt, len(prompt), steps, device)
        chunks = (512, 2048) if name == "continued" else (3 if name == "raw" else 17,)
        expected[name] = {len(prompt): whole}
        for chunk in chunks:
            expected[name][chunk] = reference_steps(reference, prompt, chunk, steps, device, whole)
    del reference
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()

    model = Qwen2.load(path, device, dtype)
    cases = []
    for name, prompt in prompts.items():
        for chunk, matched in expected[name].items():
            cache = model.new_cache(len(prompt) + steps - 1)
            ids = torch.tensor([prompt], device=device)
            for part in ids.split(chunk, dim=1):
                logits = model(part, cache)
            mismatches = []
            reference_shape_changes = []
            max_abs = max_mean = 0
            for i, ref in enumerate(matched):
                full = expected[name][len(prompt)][i]
                if ref.argmax().item() != full.argmax().item():
                    reference_shape_changes.append(i)
                actual = logits.float().cpu()
                if not torch.isfinite(actual).all():
                    raise ValueError(f"{name} step {i}: nonfinite logits")
                diff = (actual - ref).abs()
                max_abs = max(max_abs, diff.max().item())
                max_mean = max(max_mean, diff.mean().item())
                target, predicted = ref.argmax(-1, keepdim=True), actual.argmax(-1, keepdim=True)
                if predicted.item() != target.item():
                    best = ref.topk(2).values.flatten()
                    mismatches.append(dict(step=i, reference=target.item(), actual=predicted.item(),
                                           reference_margin=(best[0] - best[1]).item()))
                if i + 1 < steps:
                    logits = model(full.argmax(-1, keepdim=True).to(device), cache)
            cases.append(dict(prompt=name, prompt_tokens=len(prompt), chunk=chunk, steps=steps,
                              max_abs_logit_error=max_abs, max_step_mean_abs_logit_error=max_mean,
                              mismatches=mismatches, reference_shape_top1_changes=reference_shape_changes))
            assert cache.length == cache.capacity
    max_error, max_mean_error = (0.003, 0.0003) if dtype == torch.float32 else (0.75, 0.10)
    passed = all(not c["mismatches"] and c["max_abs_logit_error"] <= max_error
                 and c["max_step_mean_abs_logit_error"] <= max_mean_error for c in cases)
    return dict(model=str(path.resolve()), dtype=str(dtype), torch=torch.__version__,
                device=(torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else device),
                max_error_limit=max_error, mean_error_limit=max_mean_error, passed=passed, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--long-prefill", action="store_true", help="also check resumed 512- and 2048-token chunks")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    report = verify(args.model, args.device, getattr(torch, args.dtype), args.steps, args.long_prefill)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report))
    raise SystemExit(0 if report["passed"] else 1)
