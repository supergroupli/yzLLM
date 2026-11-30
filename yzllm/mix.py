"""Select mixed batches using device measurements and the two serving deadlines."""
from bisect import bisect_left
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import median

import torch


def profile_signature(directory, model):
    directory = Path(directory).resolve()
    device = model.device
    return dict(model=directory.name, config=hashlib.sha256((directory / "config.json").read_bytes()).hexdigest(),
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
                dtype=str(model.lm_head.weight.dtype), torch=str(torch.__version__), vllm=version("vllm"),
                page_size=model.paged.page_size, shared=model.paged.shared,
                rotary_store="fused_bf16_single_sdpa_v1" if model.paged.shared and device.type=="cuda" else "eager")


def interpolate(points, x):
    """Linear interpolation between measured points, clamped at the endpoints."""
    i = bisect_left(points, x, key=lambda pair: pair[0])
    if i == 0:
        return points[0][1]
    if i == len(points):
        return points[-1][1]
    a, low = points[i - 1]
    b, high = points[i]
    return low + (high - low) * (x - a) / (b - a)


class MeasuredMix:
    def __init__(self, rows, *, step_ms=50, first_ms=1000):
        if not all(math.isfinite(v) and v > 0 for v in (step_ms, first_ms)):
            raise ValueError("serving deadlines must be positive and finite")
        self.step_ms, self.first_ms = step_ms, first_ms
        curves = {}
        budgets = set()
        for row in rows:
            decode, prefill, history, tokens = (row[k] for k in ("decode", "prefill", "history", "tokens"))
            times = row["ms"]
            if (any(type(v) != int for v in (decode, prefill, history, tokens)) or decode < 0 or prefill < 1
                    or history < 0 or tokens < decode + prefill or not times
                    or any(t <= 0 or not math.isfinite(t) for t in times)):
                raise ValueError("invalid measured batch")
            points = curves.setdefault((decode, prefill), {}).setdefault(history, {})
            if tokens in points:
                raise ValueError("duplicate measured batch")
            points[tokens] = median(times)
            budgets.add(tokens)
        if not budgets:
            raise ValueError("empty batch profile")
        self.budgets = sorted(budgets)
        self.widths = sorted({prefill for _, prefill in curves})
        self.nearest = {}
        self.curves = {shape: sorted((h, sorted(points.items())) for h, points in histories.items())
                       for shape, histories in curves.items()}

    @classmethod
    def load(cls, path, signature, **targets):
        data = json.loads(Path(path).read_text())
        if data.get("version") != 1 or data.get("signature") != signature:
            raise ValueError("mixed-batch profile does not match this model, device and backend")
        return cls(data["rows"], **targets)

    def estimate(self, decodes, prefills, history, queries):
        shape = (decodes, prefills)
        if shape not in self.nearest:
            self.nearest[shape] = min(self.curves, key=lambda s: (abs(s[1] - prefills), abs(s[0] - decodes), s))
        curves = self.curves[self.nearest[shape]]
        i = bisect_left(curves, history, key=lambda pair: pair[0])
        low, a = curves[max(0, i - 1)]
        high, b = curves[min(i, len(curves) - 1)]
        first = interpolate(a, queries)
        if low == high:
            return first
        return first + (interpolate(b, queries) - first) * (history - low) / (high - low)

    def plan(self, batch, budget, now):
        hot = [(rid, req, 1) for rid, req in batch if req.generated]
        cold = [(rid, req, len(req.prompt) - req.cache.length) for rid, req in batch if not req.generated]
        if not cold:
            return hot
        # Admission is FIFO. Always advance the oldest prefill, then favour short remainders.
        oldest = cold[0]
        cold[1:] = sorted(cold[1:], key=lambda item: item[2])
        hot_count = len(hot)
        headroom = min((self.step_ms * len(req.generated) - 1000 * (now - req.first_output_at)
                        for _, req, _ in hot), default=math.inf)
        if hot:
            headroom = max(.5 * self.step_ms, min(2 * self.step_ms, headroom))
        step_limit = min(self.step_ms, headroom) if hot else math.inf
        age_ms = 1000 * (now - oldest[1].enqueued_at)
        remaining_ms = max(self.step_ms, self.first_ms - age_ms)
        pending = sum(n for _, _, n in cold)
        choices = sorted({min(q, budget) for q in self.budgets})
        best_key, best = None, None
        for width in sorted({min(w, len(cold)) for w in (1, *self.widths)}):
            group = cold[:width]
            order = sorted(range(width), key=lambda i: group[i][2])
            for total in choices:
                if total < hot_count + width:
                    continue
                left = total - hot_count
                counts = [0] * width
                for j, i in enumerate(order):
                    counts[i] = min(group[i][2], left // (width - j))
                    left -= counts[i]
                work = sum(counts)
                history = sum(n * req.cache.length for n, (_, req, _) in zip(counts, group)) / work
                ms = self.estimate(hot_count, width, history, hot_count + work)
                # Estimate decode slack and first-token pressure for both the backlog and its oldest member.
                pressure = max(1., ms / headroom, ms * pending / (work * self.first_ms),
                               ms * oldest[2] / (counts[0] * remaining_ms))
                finished = sum(n == total_left for n, (_, _, total_left) in zip(counts, group))
                # Prefer a step within the live stream deadline even when the oldest
                # prefill is overdue. Every candidate advances that prefill.
                key = (max(0., ms - step_limit), pressure, -finished, -work / ms, ms)
                if best_key is None or key < best_key:
                    best_key = key
                    best = [(rid, req, n) for (rid, req, _), n in zip(group, counts)]
                if left:
                    break  # All selected prompts fit, so larger quotas give the same batch.
        if best is None:
            raise ValueError("profile or token budget cannot schedule a decode and one prefill")
        return hot + best
