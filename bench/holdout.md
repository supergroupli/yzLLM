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
