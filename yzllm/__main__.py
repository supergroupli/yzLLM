import argparse
import json

import torch

from .engine import Engine
from .scheduler import Scheduler


def main():
    parser = argparse.ArgumentParser(description="Generate text with the yzLLM Qwen2 engine")
    parser.add_argument("--model", required=True, help="local Qwen2.5 snapshot directory")
    parser.add_argument("--prompt", required=True, action="append", help="repeat to batch several prompts")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--prefill-chunk", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--raw", action="store_true", help="use the prompt without a chat template")
    parser.add_argument("--json", action="store_true", help="also return output token IDs")
    args = parser.parse_args()
    engine = Engine(args.model, args.device, getattr(torch, args.dtype))
    try:
        prompts = [engine.encode(p, chat=not args.raw) for p in args.prompt]
        if len(prompts) == 1:
            outputs = [engine.generate(prompts[0], args.max_new_tokens, args.prefill_chunk)]
        elif args.max_new_tokens == 0:
            outputs = [engine.generate(p, 0, args.prefill_chunk) for p in prompts]
        else:
            budget = 1024 if args.prefill_chunk is None else args.prefill_chunk
            scheduler = Scheduler(engine, max_active=min(8, budget), token_budget=budget)
            pending = {scheduler.submit(p, args.max_new_tokens): [] for p in prompts}
            while scheduler:
                for event in scheduler.step():
                    pending[event.request_id].append(event.token)
            outputs = list(pending.values())
    except ValueError as error:
        parser.error(str(error))
    for output in outputs:
        result = engine.tokenizer.decode(output, skip_special_tokens=True)
        print(json.dumps({"text": result, "token_ids": output}, ensure_ascii=False) if args.json else result)


if __name__ == "__main__":
    main()
