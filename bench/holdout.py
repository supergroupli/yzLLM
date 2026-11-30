"""Reproduce the mixed 4K/8K cold and cached follow-up serving traces."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from bench.trace import write_trace


def windows(seed, repeat, directory):
    rates = [5, 5.5] if repeat == 1 else [5.5, 5]
    source = directory / str(seed)
    write_trace(source, 192, rates, 1, seed, prime_suffix=True)
    rng = Random(seed + 17)
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        for rate in rates:
            source_trial = f"mixed-{rate:g}rps-r1"
            trial = f"mixed-{rate:g}rps-r{repeat}"
            traffic = []
            for line in stream:
                row = json.loads(line)
                if row["trial"] != source_trial:
                    continue
                row["trial"] = trial
                if row["kind"] in ("warmup", "prime"):
                    row["id"] = row["id"].replace("-r1-", f"-r{repeat}-")
                    yield row
                else:
                    traffic.append(row)
                    if len(traffic) == 192:
                        break
            if len(traffic) != 192:
                raise ValueError(f"incomplete source trace for {source_trial}")
            for start in range(0, len(traffic), 12):
                block = traffic[start:start + 12]
                rng.shuffle(block)
                for i, row in enumerate(block, start):
                    offset = rng.uniform(-0.4, 0.4) if 0 < i < len(traffic) - 1 else 0
                    row.update(id=f"{trial}-{i}", at_s=(i + offset) / rate)
                    yield row


def generate(output, seeds):
    if len(seeds) != 2 or seeds[0] == seeds[1]:
        raise ValueError("provide two different seeds")
    if output.exists():
        raise FileExistsError(output)
    digest = hashlib.sha256()
    with TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp)
        artifact = directory / "generated.jsonl.gz"
        with artifact.open("xb") as raw:
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=4) as dest:
                for repeat, seed in enumerate(seeds, 1):
                    for row in windows(seed, repeat, directory):
                        line = (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")
                        digest.update(line)
                        dest.write(line)
        os.link(artifact, output)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new .jsonl.gz path")
    args = parser.parse_args()
    print(generate(args.out, args.seeds))


if __name__ == "__main__":
    main()
