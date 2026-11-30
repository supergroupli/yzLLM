# yzLLM

yzLLM is a single-device inference engine for dense Qwen2 and Qwen2.5 text models. It serves greedy completions over HTTP and SSE. Its CUDA path supports immutable shared KV pages, prefix reuse, and mixed prefill/decode batches selected with timing data from the active GPU.

yzLLM 在单设备上执行预填充和贪心解码。可选的共享 KV 页让追问直接引用已计算的前缀。CPU 模式可用于开发和核对输出。

## 快速开始 · Quick start

在干净检出中用 Python 3.11+ 安装。下面的 CPU 检查无需模型权重。
From a clean checkout, install in a virtual environment and run the CPU checks.

```bash
git clone https://github.com/supergroupli/yzLLM.git
cd yzLLM
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -m bench.check_cpu
```

已有兼容 PyTorch 环境时可直接安装。Linux CPU 环境可先执行
`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`。
CUDA 分页注意力需与设备兼容的 vLLM FlashAttention 后端，本项目在 vLLM 0.27.1 验证过此路径，可用 `python -m pip install '.[paged]'` 安装。
For Linux CPU installs, select the CPU PyTorch wheel first. The paged extra installs the tested CUDA attention backend.

将 `MODEL_DIR` 设置为本机完整的 Qwen2.5 稠密模型快照，包含分词器、配置和 safetensors 权重。
Set `MODEL_DIR` to a local dense Qwen2.5 snapshot. Start the server and send this request from another terminal. Use `--device cuda` to run on a compatible GPU.

```bash
export MODEL_DIR=/path/to/Qwen2.5-0.5B-Instruct
python -m yzllm.serve --model "$MODEL_DIR" --device cpu --port 8000
```

```bash
curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"yzllm","prompt":"The capital of France is","max_tokens":8,"temperature":0,"stream":true}'
```

预期响应为连续的 `data:` 事件，最后为 `[DONE]`。The response streams completion events and ends with `[DONE]`.
[贡献与性能复现 · Contributing](CONTRIBUTING.md)

## Correctness

Run `python -m bench.check_cpu` from the checkout. With a local model, `python -m bench.verify --help` describes the comparison with a separate Transformers forward pass. Use `python -m yzllm.serve --help` for service limits, the device selection and optional CUDA paths.

## Contributing

See the [contribution guide](CONTRIBUTING.md) for CPU checks and the evidence to include with a performance change.

## Reproducing a mixed-load benchmark

The [benchmark protocol](bench/holdout.md) includes a standard-library workload generator, input hashes, server flags and scoring commands. Evaluate cold requests separately from cached follow-ups when changing the scheduler.

## Earlier serving measurements

The initial Qwen2.5-7B BF16 experiment used an RTX 5090, a 4 requests/s arrival rate and 32 output tokens per request. With a 2,048-token batch budget the early implementation served 3.57 requests/s and met both latency targets for 4 of 96 requests. vLLM and SGLang met the targets for 96 of 96. These figures describe the original implementation and workload. The [initial experiment notes](https://github.com/supergroupli/yzLLM/blob/6798210eba6f3a0eecdb876e20939d6d576ac1df/README.md) document the original setup.
