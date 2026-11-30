"""Produce the exact token IDs and open-loop arrival times for every engine."""

import argparse
import gzip
import io
import json
import math
import random
from pathlib import Path


def tokens(rng, count):
    # Ordinary Qwen vocabulary IDs. No chat template or special tokens.
    return [rng.randrange(1000, 20000) for _ in range(count)]


def write_trace(path, count, rates, repeats, seed, *, prime_suffix=False):
    rng = random.Random(seed)
    with (path.open("xb") as raw,
          gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=4) as archive,
          io.TextIOWrapper(archive, encoding="utf-8", newline="\n") as stream):
        for repeat in range(repeats):
            cases = [("cold", rates[len(rates) // 2]), ("followup", rates[len(rates) // 2])]
            cases.extend(("mixed", rate) for rate in rates)
            for case, rate in cases:
                trial = f"{case}-{rate:g}rps-r{repeat + 1}"
                prefixes = [tokens(rng, 2048) for _ in range(4)]

                def record(index, kind, at, prompt, output):
                    row = dict(trial=trial, id=f"{trial}-{index}", kind=kind,
                               at_s=at, prompt=prompt, output=output)
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")

                # Exercise both prefill and decode outside the measurement window.
                record("warm", "warmup", 0, tokens(rng, 4096), 32)
                if case != "cold":
                    for i, prefix in enumerate(prefixes):
                        # One distinct token allows engines retaining all but the last input
                        # token to publish the entire shared prefix, including its final page.
                        record(f"prime{i}", "prime", 0, prefix + [24000+i] if prime_suffix else prefix, 1)
                for i in range(count):
                    cold = case == "cold" or (case == "mixed" and i % 3 == 0)
                    if cold:
                        prompt = tokens(rng, 4096 if i % 2 == 0 else 8192)
                    else:
                        prompt = prefixes[i % len(prefixes)] + tokens(rng, 64)
                    record(i, "cold" if cold else "followup", i / rate, prompt, 32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--requests", type=int, default=48)
    parser.add_argument("--rates", type=float, nargs="+", default=[2, 4, 8])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=243)
    parser.add_argument("--prime-suffix", action="store_true")
    args = parser.parse_args()
    if args.requests < 1 or args.repeats < 1 or not all(math.isfinite(r) and r > 0 for r in args.rates):
        parser.error("requests, rates and repeats must be positive")
    if len(set(args.rates)) != len(args.rates):
        parser.error("rates must be unique")
    write_trace(args.output, args.requests, sorted(args.rates), args.repeats, args.seed,
                prime_suffix=args.prime_suffix)
