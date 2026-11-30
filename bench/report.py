"""Pool repetitions and check coverage before comparing the finished baselines."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path


def p95(values):
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1] if values else None


def number(value, digits=1):
    return "—" if value is None else f"{value:.{digits}f}"


def build(root, trace, configs):
    with trace.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    expected = {}
    with gzip.open(trace, "rt") as stream:
        for r in map(json.loads, stream):
            if r["kind"] not in {"warmup", "prime"}:
                expected[r["id"]] = (r["trial"], r["kind"], len(r["prompt"]), r["output"], r["at_s"])
    table = []
    reference = None
    for name in configs:
        directory = root / name
        manifest = json.loads((directory / "manifest.json").read_text())
        if not manifest["completed"] or manifest["trace_sha256"] != digest:
            raise ValueError(f"{name}: incomplete run or different trace")
        setup = (manifest["gpu"]["uuid"], manifest["model"], manifest["ttft_limit_ms"],
                 manifest["tpot_limit_ms"], manifest["code_sha256"]["replay.py"], manifest.get("trial_prefix", ""))
        if reference is not None and setup != reference:
            raise ValueError(f"{name}: device, model, latency targets or client code differ")
        reference = setup
        trials = json.loads((directory / "trials.json").read_text())
        groups = defaultdict(list)
        seen = set()
        for r in map(json.loads, (directory / "requests.jsonl").read_text().splitlines()):
            rid = r["id"]
            trial, *fields = expected[rid]
            if rid in seen or fields != [r["kind"], r["prompt_tokens"], r["output_tokens"], r["at_s"]]:
                raise ValueError(f"{name}: invalid sample {rid}")
            seen.add(rid)
            groups[trial.rsplit("-r", 1)[0]].append(r)
        if seen != {rid for rid, fields in expected.items() if fields[0].startswith(setup[5])}:
            raise ValueError(f"{name}: missing samples")
        for group, rows in groups.items():
            elapsed = sum(t["elapsed_s"] for k, t in trials.items() if k.rsplit("-r", 1)[0] == group)
            passed = [r for r in rows if r["ttft_ms"] <= setup[2] and r["tpot_ms"] <= setup[3]]
            good = len(passed)
            by_kind = {kind: {"requests": sum(r["kind"] == kind for r in rows),
                              "good": sum(r["kind"] == kind for r in passed)}
                       for kind in ("cold", "followup")}
            hits = [r["cached_tokens"] for r in rows]
            if ("--enable-cache-report" in manifest["command"] and
                    "'sglang': '0.5.17'" in manifest["versions"]):
                # UsageProcessor._details_if_cached omits the details object for zero hits.
                hits = [h if h is not None else 0 for h in hits]
            uncached_rate = None
            if None not in hits:
                uncached_rate = (sum(r["prompt_tokens"] for r in rows) - sum(hits)) / elapsed
            table.append(dict(config=name, workload=group, n=len(rows), rps=len(rows) / elapsed,
                              goodput=good / elapsed, good=good, by_kind=by_kind, uncached_tok_s=uncached_rate,
                              cold_ttft=p95([r["ttft_ms"] for r in rows if r["kind"] == "cold"]),
                              followup_ttft=p95([r["ttft_ms"] for r in rows if r["kind"] == "followup"]),
                              cold_queue=p95([r["queue_ms"] for r in rows if r["kind"] == "cold" and r.get("queue_ms") is not None]),
                              followup_queue=p95([r["queue_ms"] for r in rows if r["kind"] == "followup" and r.get("queue_ms") is not None]),
                              tpot=p95([r["tpot_ms"] for r in rows]),
                              dispatch_lag=p95([r["dispatch_lag_ms"] for r in rows])))
    return digest, reference, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--trace", type=Path, help="use a trace from a previous run directory")
    parser.add_argument("--configs", nargs="+", default=["vllm-c2048", "sglang-c2048", "sglang-c4096", "vllm-c4096"])
    args = parser.parse_args()
    digest, ref, rows = build(args.run, args.trace or args.run / "trace.jsonl.gz", args.configs)
    lines = ["# 单卡 7B 服务性能", "",
             f"模型快照 `{Path(ref[1]).name}`。GPU UUID 为 `{ref[0]}`。",
             f"轨迹 SHA-256 为 `{digest}`。每行合并同一设置的重复回放。",
             f"达标请求需同时满足首段可见文本延迟 ≤ {ref[2]:g} ms 和后续平均每 token 时间 ≤ {ref[3]:g} ms。",
             "吞吐使用完成总量除以各轮实测时长之和。P95 从逐请求记录合并计算。",
             "未缓存输入吞吐按完成请求的输入 token 数减去缓存命中数，再除以各轮实测时长之和。", "",
             "| 引擎与分块 | 流量与发送速率 | 达标/完成 | 完成 req/s | 达标 req/s | 冷输入首段 P95 ms | 追问首段 P95 ms | TPOT P95 ms | 未缓存输入 tok/s |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['config']} | {r['workload']} | {r['good']}/{r['n']} | {r['rps']:.2f} | "
                     f"{r['goodput']:.2f} | {number(r['cold_ttft'])} | {number(r['followup_ttft'])} | "
                     f"{r['tpot']:.1f} | {number(r['uncached_tok_s'], 0)} |")
    if any(r["cold_queue"] is not None or r["followup_queue"] is not None for r in rows):
        lines.extend(["", "## 服务端逐请求排队时间", "",
                      "| 引擎 | 负载 | 冷输入排队 P95 ms | 追问排队 P95 ms |", "|---|---|---:|---:|"])
        for r in rows:
            lines.append(f"| {r['config']} | {r['workload']} | {number(r['cold_queue'], 3)} | {number(r['followup_queue'], 3)} |")
    (args.run / "summary.md").write_text("\n".join(lines) + "\n")
    (args.run / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
