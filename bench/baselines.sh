#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "usage: bash bench/baselines.sh GPU_INDEX LOCAL_MODEL_DIRECTORY NEW_RESULTS_DIRECTORY" >&2
    exit 2
fi
gpu=$1
model=$2
out=$3
envs=${YZ_CONDA_ENVS:-"$HOME/miniconda3/envs"}
client="$envs/vllm-env/bin/python"
mkdir -p "$(dirname "$out")"
mkdir "$out"
"$client" -m bench.trace "$out/trace.jsonl.gz"
for pair in vllm:2048 sglang:2048 sglang:4096 vllm:4096; do
    engine=${pair%:*}
    chunk=${pair#*:}
    "$client" -m bench.run --engine "$engine" --env "$envs/$engine-env" --model "$model" \
        --gpu "$gpu" --chunk "$chunk" --trace "$out/trace.jsonl.gz" --out "$out/$engine-c$chunk"
done
