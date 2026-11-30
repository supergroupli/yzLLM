"""Launch one baseline on an idle GPU, replay the trace, and release the GPU."""

import argparse
import asyncio
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

from bench.replay import replay


def gpu_info(index):
    fields = ["uuid", "name", "driver_version", "memory.total", "memory.used", "utilization.gpu"]
    data = subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-gpu=" + ",".join(fields),
                                    "--format=csv,noheader,nounits"], text=True)
    return dict(zip(fields, next(csv.reader([data.strip()], skipinitialspace=True)), strict=True))


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def command(args, port):
    python = str(args.env / "bin/python")
    if args.engine == "yzllm":
        backend = ["--paged-kv"] if getattr(args, "paged_kv", False) else []
        if getattr(args, "shared_prefix_pages", False):
            backend.append("--shared-prefix-pages")
        if getattr(args, "mix_profile", None):
            backend.extend(["--mix-profile", str(args.mix_profile.resolve())])
        if getattr(args, "rms512", False):
            backend.append("--rms512")
        if getattr(args, "protect_reused_prefixes", False):
            backend.append("--protect-reused-prefixes")
        return [python, "-m", "yzllm.serve", "--model", str(args.model), "--served-model-name", "yz-bench",
                "--port", str(port), "--max-context", "8704", "--max-active", "16", "--token-budget", str(args.chunk),
                "--prefix-cache-tokens", str(args.prefix_cache_tokens), *backend]
    common = ["--host", "127.0.0.1", "--port", str(port), "--served-model-name", "yz-bench",
              "--dtype", "bfloat16"]
    if args.engine == "vllm":
        return [str(args.env / "bin/vllm"), "serve", str(args.model), *common,
                "--generation-config", "vllm", "--max-model-len", "8704", "--max-num-seqs", "16",
                "--gpu-memory-utilization", "0.85", "--enable-prefix-caching",
                "--enable-chunked-prefill", "--max-num-batched-tokens", str(args.chunk),
                "--enable-prompt-tokens-details"]
    return [python, "-m", "sglang.launch_server", "--model-path", str(args.model), *common,
            "--context-length", "8704", "--max-running-requests", "16",
            "--mem-fraction-static", str(getattr(args, "sglang_mem_fraction", None) or 0.85),
            "--chunked-prefill-size", str(args.chunk), "--stream-interval", "1",
            "--enable-cache-report", "--enable-metrics"]


def ready(process, port, timeout):
    deadline = time.monotonic() + timeout
    while process.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as response:
                if any(m["id"] == "yz-bench" for m in json.load(response)["data"]):
                    return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(2)
    raise RuntimeError(f"server readiness failed (exit={process.poll()}); see server.log")


def stop_group(process):
    # The server starts in its own session. Its workers may outlive the API parent.
    for sig, wait in ((signal.SIGTERM, 25), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.25)
    process.wait(timeout=5)


def interrupt_run(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["vllm", "sglang", "yzllm"], required=True)
    parser.add_argument("--env", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--prefix-cache-tokens", type=int, default=0, help="yzLLM reusable KV capacity")
    parser.add_argument("--paged-kv", action="store_true", help="run yzLLM with paged vLLM FA2 for mixed prefill")
    parser.add_argument("--shared-prefix-pages", action="store_true")
    parser.add_argument("--mix-profile", type=Path)
    parser.add_argument("--ttft-ms", type=float, default=1000)
    parser.add_argument("--tpot-ms", type=float, default=50)
    parser.add_argument("--startup-timeout", type=float, default=1200)
    parser.add_argument("--rms512", action="store_true", help="enable yzLLM's 512-row BF16 RMSNorm kernel")
    parser.add_argument("--protect-reused-prefixes", action="store_true", help="reserve cache space for reused prefix pages")
    parser.add_argument("--sglang-mem-fraction", type=float, help="SGLang static memory fraction (default 0.85)")
    parser.add_argument("--queue-timings", action="store_true", help="collect engine-reported per-request queue times")
    parser.add_argument("--trial-prefix", default="", help="replay trials whose names start with this string")
    args = parser.parse_args()
    if (args.paged_kv or args.shared_prefix_pages or args.mix_profile or args.rms512 or args.protect_reused_prefixes) and args.engine != "yzllm":
        parser.error("yzLLM page and scheduling options apply only to --engine yzllm")
    if args.sglang_mem_fraction is not None and (args.engine != "sglang" or not 0 < args.sglang_mem_fraction < 1):
        parser.error("--sglang-mem-fraction requires --engine sglang and a fraction between 0 and 1")
    if args.mix_profile and not args.shared_prefix_pages:
        parser.error("--mix-profile requires --shared-prefix-pages")
    info = gpu_info(args.gpu)
    signal.signal(signal.SIGTERM, interrupt_run)
    with open(f"/tmp/yzllm-{os.getuid()}-{info['uuid']}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = gpu_info(args.gpu)
        # Utilization may still reflect the preceding sample just after a
        # finished process releases all of its memory.
        if int(info["memory.used"]) <= 256 and int(info["utilization.gpu"]) > 5:
            time.sleep(1.5)
            info = gpu_info(args.gpu)
        if int(info["memory.used"]) > 256 or int(info["utilization.gpu"]) > 5:
            raise RuntimeError(f"GPU {args.gpu} is in use: {info}")
        serve_and_replay(args, info, Path.cwd())


def serve_and_replay(args, info, worktree):
    """Launch under the caller's physical GPU lease and preserve the request-level evidence."""
    args.out.mkdir(parents=True, exist_ok=False)
    port = free_port()
    cmd = command(args, port)
    if args.queue_timings:
        cmd.append({"vllm": "--enable-per-request-metrics", "sglang": "--enable-request-time-stats-logging",
                    "yzllm": "--queue-timings"}[args.engine])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=info["uuid"], CONDA_PREFIX=str(args.env),
               PATH=f"{args.env}/bin:/usr/local/cuda/bin:{os.environ['PATH']}",
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1",
               OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    packages = ["torch", "transformers", "flashinfer-python"]
    if args.engine != "yzllm":
        packages.insert(0, args.engine)
    versions = subprocess.check_output([str(args.env / "bin/python"), "-c",
        "import sys, importlib.metadata as m; print(sys.version); "
        "print({p:m.version(p) for p in sys.argv[1:]})", *packages], text=True, env=env)
    with args.trace.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    metadata = dict(command=cmd, versions=versions, trace_sha256=digest, gpu_index=args.gpu,
                    gpu=info, model=str(args.model.resolve()), ttft_limit_ms=args.ttft_ms,
                    tpot_limit_ms=args.tpot_ms, trial_prefix=args.trial_prefix,
                    queue_timings=args.queue_timings, completed=False)
    metadata["code_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in Path(__file__).parent.glob("*.py") if p.name != "verify.py"}
    if args.engine == "yzllm":
        metadata["engine_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in (worktree / "yzllm").glob("*.py")}
    metadata["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=worktree, text=True).strip()
    if getattr(args, "mix_profile", None):
        metadata["profile_sha256"] = hashlib.sha256(args.mix_profile.read_bytes()).hexdigest()
    manifest = args.out / "manifest.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    with (args.out / "server.log").open("x") as log:
        process = subprocess.Popen(cmd, cwd=worktree, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ready(process, port, args.startup_timeout)
            asyncio.run(replay(args.trace, port, "yz-bench", args.out, args.ttft_ms, args.tpot_ms,
                               args.trial_prefix, args.engine if args.queue_timings else None))
            metadata["completed"] = True
        except BaseException as exc:
            metadata["error"] = repr(exc)
            raise
        finally:
            stop_group(process)
            metadata["gpu_after_stop"] = gpu_info(args.gpu)
            manifest.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
