# Reproducing mixed serving traces

From the repository root, Python and the standard library suffice to generate the input. Each seed contributes one window at 5 and one at 5.5 requests per second. Each window has 32 new 4,096-token prompts, 32 new 8,192-token prompts and 128 follow-ups with a 2,048-token reusable prefix and 64 new tokens. The trace includes unscored warmup and prefix-priming requests. The 192 scored requests per window each generate 32 tokens. The second seed reverses the load order.

```sh
python -m bench.holdout --seeds 630971 630972 --out confirmation.jsonl.gz
```

The command prints the SHA-256 of the **uncompressed JSONL**. Compare it with the corresponding entry below. The output contains the prompt token IDs, per-request arrival times and output lengths consumed by the HTTP replay client.

| Input | Ordered seeds | SHA-256 of uncompressed JSONL |
|---|---|---|
| Previous confirmation | 630971, 630972 | `b6a70fed9bfbde83bcc84b46d194e1c753ebe5e4940d8257800995133217339c` |
| Cold scheduling A | 778431, 778432 | `07fe601f9e9c55df1e78564dfd0946fafec7028374c5beadeffef0318d83c532` |
| Cold scheduling B | 778451, 778452 | `4ceace42ec732537056b08788526d0a9dbc64aee3f567ede4cccae6e0a825bd2` |

Serve the same Qwen2.5-7B-Instruct BF16 checkpoint and use identical trace bytes for every engine. The reported goodput counts requests with a first visible token within 1,000 ms and a mean subsequent token interval within 50 ms, divided by actual wall time through drain. Score each load separately and report cold and follow-up outcomes. Published seeds serve reproducibility. For independent confirmation of a tuned candidate, freeze new seeds before observing its performance.

## Running and scoring the three servers

Use an idle Linux CUDA GPU. Set `MODEL_DIR` to a local copy of Qwen/Qwen2.5-7B-Instruct (the measured snapshot was `a09a35458c702b33eeacc393d103063234e8bc28`). Set `GPU_INDEX` to the physical card index. Run the client from the repository root in the yzLLM environment with the paged extra installed. Set `VLLM_ENV` and `SGLANG_ENV` to environment directories containing the respective servers. The comparison used vLLM 0.27.1 and SGLang 0.5.17.

```bash
YZ_ENV=$(python -c 'import sys; print(sys.prefix)')
ROOT_OUT=$(mktemp -d)
MODEL_DIR=$(realpath "$MODEL_DIR")
TRACE="$ROOT_OUT/trace.jsonl.gz"
python -m bench.holdout --seeds 630971 630972 --out "$TRACE"
CUDA_VISIBLE_DEVICES="$GPU_INDEX" python -m bench.calibrate_mix \
  --model "$MODEL_DIR" --out "$ROOT_OUT/profile.json"
common=(--gpu "$GPU_INDEX" --model "$MODEL_DIR" --trace "$TRACE" --trial-prefix mixed-)
python -m bench.run "${common[@]}" --engine yzllm --env "$YZ_ENV" --out "$ROOT_OUT/yzllm" \
  --chunk 2048 --shared-prefix-pages --prefix-cache-tokens 32768 \
  --mix-profile "$ROOT_OUT/profile.json" --rms512 --protect-reused-prefixes
python -m bench.run "${common[@]}" --engine vllm --env "$VLLM_ENV" \
  --chunk 512 --out "$ROOT_OUT/vllm512"
python -m bench.run "${common[@]}" --engine vllm --env "$VLLM_ENV" \
  --chunk 2048 --out "$ROOT_OUT/vllm2048"
python -m bench.run "${common[@]}" --engine sglang --env "$SGLANG_ENV" \
  --chunk 2048 --sglang-mem-fraction 0.80 --out "$ROOT_OUT/sglang"
python -m bench.report "$ROOT_OUT" --trace "$TRACE" --configs yzllm vllm512 vllm2048 sglang
```

Each command starts a fresh service and writes its arguments, GPU identity and software versions to `manifest.json`, and per-request measurements to `requests.jsonl`. The summary includes elapsed-time-weighted goodput for each load and configuration. Check `server.log` to see which graph and attention paths each reference actually selected. Repeat with different seeds and reverse the server order for independent comparisons.
