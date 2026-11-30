# Contributing · 贡献指南

Use the installation steps in the [quick start](README.md#快速开始--quick-start). Run `python -m bench.check_cpu` from the checkout before submitting a change. For scheduling or cache changes, include a regression that exercises the affected path, including request cancellation or eviction when relevant.

提交调度或缓存改动时，请附针对所改路径的回归检查。提交性能改动时，请给出其他人能在自己的硬件上重跑的命令，并记录以下条件。

- Commits and commands for both the candidate and the baseline, including server flags and framework versions.
- GPU model, driver, precision and model revision.
- Workload generator or shareable trace, seeds, input and output lengths, prefix reuse and arrival rate.
- Warmup, independent repetitions, timing boundaries, latency targets and how qualifying requests per second are counted. Report cold inputs and follow-ups separately.

Include numerical or generation checks for model and kernel changes. Use small public fixtures or a deterministic generator for reproductions.
