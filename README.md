# yzLLM

yzLLM 直接加载本地 Qwen2.5 稠密模型的 safetensors 权重，用 PyTorch 执行前向、分块预填充和带 KV 缓存的贪心解码。每个请求按输入长度和输出预算分配连续的缓存。Transformers 用于分词、对话模板以及独立的正确性核验。

## 243 实测记录

2026 年 11 月 20 日的三引擎对照在同一张 RTX 5090 上轮流服务 Qwen2.5-7B-Instruct BF16。流量以每秒 4 个请求到达，每条追问有 2048 个可复用 token，每个请求固定生成 32 个 token。两轮共 96 个请求。

在 2048 单步 token 预算下，关闭前缀缓存的早期版本完成 2.79 请求/秒。使用 32768-token 缓存并修正淘汰顺序后，64 条追问全部命中完整前缀，吞吐为 3.48 请求/秒。在长上下文解码中避免拼接和展开大块 KV 后，当前版本完成 3.57 请求/秒，追问首段延迟 P95 为 436 ms。相同负载下，vLLM 和 SGLang 分别完成 3.94 和 3.93 请求/秒。按首段 1 秒、后续平均每 token 50 ms 的双重门槛，当前 yzLLM 达标 4/96，两套基线均达标 96/96。缩小 yzLLM 的单步预算至 512 后，追问首段 P95 为 161 ms，冷请求首段 P95 为 6.76 秒。

- `yzllm-kv-0` 是关闭缓存的对照。`yzllm-kv-32768` 是首轮淘汰实现，`yzllm-lru-*` 使用修正后的最近使用顺序，`yzllm-gqa-*` 加入长上下文注意力改动。[三引擎对照与优化实验](runs/three-engine-5090/summary.md)
- 两套基线另在同一张卡上测试了纯冷、纯追问和 2/4/8 请求每秒的混合流量，共 1920 个计量请求。[完整基线](runs/baseline-5090/summary.md)
- 独立的 2048 分块诊断以服务端时钟统计每个请求的队列时间。[排队诊断](runs/queues/summary.md)
- yzLLM 在调整解码内核选择前也回放了完整负载。四路 2048-token 上下文的独立解码计时中，调整前后单步中位数分别为 30.96 和 27.77 ms。[完整负载对照](runs/yzllm-full-baseline/summary.md) · [解码计时记录](runs/decode-study)
- 数值核验覆盖 0.5B、7B 的 BF16 和 0.5B 的 FP32。0.5B BF16 有一例单跑与混批在第 8 个输出 token 处分叉，独立的批处理参考在本组 25 个位置与 yzLLM 的 top-1 一致。[数值与生命周期核验](runs/validation)

## 在 243 上生成文本

```bash
cd /media/home/lichaoqun/yzLLM推理引擎
PY="$HOME/miniconda3/envs/vllm-env/bin/python"
HUB="$HOME/.cache/huggingface/hub"
SMALL="$HUB/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
LARGE="$HUB/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
```

选择空闲卡，将下面的 `GPU_INDEX` 改为它的编号。

```bash
GPU_INDEX=1
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=uuid --format=csv,noheader)"
export HF_HUB_OFFLINE=1
"$PY" -m yzllm --model "$SMALL" --prompt "法国的首都是哪里？只回答城市名。" \
    --max-new-tokens 16 --prefill-chunk 16 --json
```

`--raw` 使用原始文本。`--prefill-chunk` 指定每次前向最多处理多少个输入 token，省略时整段预填充。命令默认使用 BF16 和聊天模板。将模型路径替换为 `"$LARGE"` 可加载 7B 的四个分片。

重复传入 `--prompt` 会启用连续批处理。多个请求共享线性层的矩阵乘，注意力和 KV 缓存按请求隔离。小批次通过块对角掩码共用一次注意力计算，较长输入按请求执行注意力。批处理时 `--prefill-chunk` 是整批单步 token 预算，默认 1024。Python 调用方可以在两次 `Scheduler.step()` 之间用 `submit()` 加入新请求，或用 `cancel()` 取消排队中和执行中的请求。调度器按活跃请求数和预留 KV token 数控制准入，每步为已有解码请求留一个位置，其余预算分给预填充。

```bash
"$PY" -m yzllm --model "$SMALL" --prompt "法国的首都？" --prompt "德国的首都？" --json
```

## 本机流式服务

```bash
"$PY" -m yzllm.serve --model "$LARGE" --port 8000 --served-model-name yzllm
```

另开一个终端，可以用原始文本或单个 token ID 数组调用补全接口。服务使用贪心解码，返回普通 JSON 或 SSE 流。

```bash
curl -N http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model":"yzllm","prompt":"The capital of France is","max_tokens":12,"temperature":0,"stream":true}'
```

每个请求在自己的 KV 缓存中追加 token。启动服务时添加 `--prefix-cache-tokens 32768` 可启用跨请求复用，默认容量为零。缓存按 128 个 token 的完整块匹配，保存已完成预填充的 KV 快照。命中块复制到新请求的私有缓存，释放旧请求不影响新请求。达到容量上限时逐块淘汰近期较少使用的叶节点，响应中的 `cached_tokens` 报告实际命中长度。

## 逐步核对输出

```bash
"$PY" -m bench.verify --model "$SMALL" --dtype float32 --out check-small-fp32.json
"$PY" -m bench.verify --model "$SMALL" --dtype bfloat16 --out check-small-bf16.json
"$PY" -m bench.verify --model "$LARGE" --dtype bfloat16 --out check-large-bf16.json
```

每次运行先加载参考模型，保存 logits，再释放模型并运行 yzLLM。英文续写、中文对话和长输入各检查 8 个位置，包括整段和分块预填充。对齐切块、精度和输入历史后，检验完整词表的 logits 误差和贪心 token。报告同时记录参考模型自身随切块变化出现的 top-1 差异。

`"$PY" -m bench.check_batch --model "$SMALL" --out check-batch.json` 还会检查中途加入、取消、缓存释放及 KV 预算。批处理参考前向使用独立的块对角因果掩码。报告记录每行的输出与误差，以及相同请求单独运行的结果。

## 重跑 7B 在线基线

```bash
bash bench/baselines.sh "$GPU_INDEX" "$LARGE" runs/my-comparison
"$PY" -m bench.report runs/my-comparison
```

脚本使用现有的 `vllm-env` 和 `sglang-env`，在同一张卡上依次启动回环地址上的临时服务。每套引擎分别使用 2048 和 4096 的分块设置，BF16、上下文上限 8704、最多 16 个活跃请求，启用各自的前缀缓存。启动参数、软件版本和 GPU UUID 随每轮结果保存。每次运行使用新的结果目录。

轨迹是合成的 token ID 序列。冷请求为 4096 或 8192 个输入 token。追问复用四个已预热会话之一的 2048-token 前缀，追加 64 个新 token。混合流量每三个请求含一个冷请求和两个追问。每个测量请求固定输出 32 个 token，客户端检查服务端的实际输入和输出计数。每轮使用独立内容预热和建立前缀，所有引擎回放同一份压缩轨迹。

纯冷和纯追问以 4 请求/秒发送。混合流量测试 2、4、8 请求/秒，每种设置 48 个请求、重复两次。客户端记录首段可见文本时间、最后一段文本时间、流式片段间隔、完成时间和调度发送偏差。TPOT 为首段到末段文本的时间除以输出 token 数减一。达标吞吐默认要求首段延迟在 1 秒内、TPOT 在 50 ms 内。请求级首段延迟包含排队、计算与本机传输时间。

运行目录中的 `summary.md` 汇总结果，`trace.jsonl.gz` 包含每个请求的完整 token ID 和到达时刻。各配置的 `requests.jsonl`、`trials.json`、`manifest.json` 和 `server.log` 分别保存逐请求采样、每轮指标、复现参数和服务日志。

需要定位排队时，可单独启用引擎的逐请求计时。下面复用上述轨迹中 4 请求/秒的两轮混合负载，记录服务端队列时间与客户端首段延迟。

```bash
for engine in vllm sglang; do
    "$PY" -m bench.run --engine "$engine" --env "$HOME/miniconda3/envs/$engine-env" \
        --model "$LARGE" --gpu "$GPU_INDEX" --chunk 2048 --queue-timings \
        --trial-prefix mixed-4rps- --trace runs/my-comparison/trace.jsonl.gz \
        --out "runs/my-queue/$engine"
done
```

将 yzLLM 接入相同的 4 请求/秒回放时使用下面的命令。

```bash
"$PY" -m bench.run --engine yzllm --env "$HOME/miniconda3/envs/vllm-env" \
    --model "$LARGE" --gpu "$GPU_INDEX" --chunk 2048 --trial-prefix mixed-4rps- \
    --trace runs/my-comparison/trace.jsonl.gz --out runs/my-yzllm
```

在一份新结果目录重复该命令，添加 `--prefix-cache-tokens 32768` 即可测量同一执行器的前缀复用收益。`"$PY" -m bench.check_prefix --model "$SMALL" --out check-prefix.json` 检查前缀分叉、淘汰、缓存之间的写入隔离，以及命中和重算的模型输出。
