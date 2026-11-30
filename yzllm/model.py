"""Qwen2 inference using PyTorch kernels and a request-owned KV cache."""

import json
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F


class KVCache:
    def __init__(self, layers, heads, capacity, width, device, dtype):
        self.capacity = capacity
        self.length = 0
        self.data = torch.empty((layers, 2, 1, heads, capacity, width), device=device, dtype=dtype)


@dataclass
class Span:
    cache: KVCache
    packed: slice
    mask: torch.Tensor | None


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, x):
        wide = x.float()
        normalized = wide * (wide.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return normalized.to(x.dtype) * self.weight


def rotate(x, cos, sin):
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        size = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.width = size // self.heads
        self.q_proj = nn.Linear(size, self.heads * self.width, bias=True)
        self.k_proj = nn.Linear(size, self.kv_heads * self.width, bias=True)
        self.v_proj = nn.Linear(size, self.kv_heads * self.width, bias=True)
        self.o_proj = nn.Linear(size, size, bias=False)

    def attend(self, q, keys, values, mask, causal):
        grouped = self.heads != self.kv_heads
        if mask is not None and grouped:
            # Masked grouped SDPA selects a different accumulation path from
            # Transformers on CUDA. Expand the heads for this prefill chunk.
            repeats = self.heads // self.kv_heads
            keys = keys.repeat_interleave(repeats, dim=1)
            values = values.repeat_interleave(repeats, dim=1)
        return F.scaled_dot_product_attention(
            q, keys, values, attn_mask=mask,
            is_causal=causal, enable_gqa=grouped and mask is None,
        )

    def forward(self, x, cos, sin, spans, layer, packed_mask):
        count = x.shape[1]
        q = self.q_proj(x).view(1, count, self.heads, self.width).transpose(1, 2)
        k = self.k_proj(x).view(1, count, self.kv_heads, self.width).transpose(1, 2)
        v = self.v_proj(x).view(1, count, self.kv_heads, self.width).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        keys, values = [], []
        for span in spans:
            start = span.cache.length
            end = start + span.packed.stop - span.packed.start
            ks, vs = span.cache.data[layer].unbind(0)
            ks[:, :, start:end].copy_(k[:, :, span.packed])
            vs[:, :, start:end].copy_(v[:, :, span.packed])
            keys.append(ks[:, :, :end])
            values.append(vs[:, :, :end])
        if packed_mask is not None:
            out = self.attend(q, torch.cat(keys, dim=2), torch.cat(values, dim=2), packed_mask, False)
        else:
            parts = [self.attend(q[:, :, s.packed], ks, vs, s.mask, s.cache.length == 0 and ks.shape[2] > 1)
                     for s, ks, vs in zip(spans, keys, values)]
            out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
        return self.o_proj(out.transpose(1, 2).reshape(1, count, -1))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        size, inner = cfg["hidden_size"], cfg["intermediate_size"]
        self.gate_proj = nn.Linear(size, inner, bias=False)
        self.up_proj = nn.Linear(size, inner, bias=False)
        self.down_proj = nn.Linear(inner, size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, spans, layer, packed_mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, spans, layer, packed_mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg["num_hidden_layers"]))
        self.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])


class Qwen2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = Decoder(cfg)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)
        self.max_context = cfg["max_position_embeddings"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.width = cfg["hidden_size"] // cfg["num_attention_heads"]

    @classmethod
    def load(cls, directory, device="cuda", dtype=torch.bfloat16):
        directory = Path(directory)
        cfg = json.loads((directory / "config.json").read_text())
        if (cfg["model_type"] != "qwen2" or cfg["hidden_act"] != "silu" or
                cfg.get("use_sliding_window") or cfg.get("rope_scaling") or
                cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
                != cfg["hidden_size"] // cfg["num_attention_heads"]):
            raise ValueError("Supported architecture: dense Qwen2 with full attention and default RoPE")
        with torch.device("meta"):
            model = cls(cfg)
        index = directory / "model.safetensors.index.json"
        shards = (sorted(set(json.loads(index.read_text())["weight_map"].values()))
                  if index.is_file() else ["model.safetensors"])
        weights = {}
        for shard in shards:
            with safe_open(directory / shard, framework="pt", device="cpu") as data:
                for name in data.keys():
                    weights[name] = data.get_tensor(name).to(device=device, dtype=dtype)
        if cfg["tie_word_embeddings"]:
            weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
        model.load_state_dict(weights, strict=True, assign=True)
        frequencies = 1 / (cfg["rope_theta"] ** (torch.arange(0, model.width, 2, device=device,
                                                              dtype=torch.float32) / model.width))
        positions = torch.arange(model.max_context, device=device, dtype=torch.float32)
        angles = torch.outer(positions, frequencies)
        angles = torch.cat((angles, angles), dim=-1)
        model.register_buffer("cos", angles.cos().to(dtype), persistent=False)
        model.register_buffer("sin", angles.sin().to(dtype), persistent=False)
        return model.requires_grad_(False).eval()

    @property
    def device(self):
        return self.lm_head.weight.device

    def new_cache(self, capacity):
        if not 0 < capacity <= self.max_context:
            raise ValueError(f"KV capacity must be between 1 and {self.max_context}")
        return KVCache(len(self.model.layers), self.kv_heads, capacity, self.width,
                       self.device, self.lm_head.weight.dtype)

    def forward(self, ids, cache):
        """Append one contiguous span; return next-token logits at its last position."""
        return self.forward_many([(ids, cache)])

    @torch.inference_mode()
    def forward_many(self, items):
        """Pack linear layers across requests, while attention and KV remain request-local."""
        if not items or len({id(cache) for _, cache in items}) != len(items):
            raise ValueError("expected one span per distinct active request")
        spans, positions = [], []
        offset = 0
        for ids, cache in items:
            if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
                raise ValueError("expected token IDs shaped [1, nonempty sequence]")
            count = ids.shape[1]
            start, end = cache.length, cache.length + count
            if end > cache.capacity:
                raise ValueError("request exceeds its KV capacity")
            mask = None
            if start and count > 1:
                keys = torch.arange(end, device=ids.device)
                mask = keys.unsqueeze(0) <= keys[start:].unsqueeze(1)
            spans.append(Span(cache, slice(offset, offset + count), mask))
            positions.append(slice(start, end))
            offset += count
        packed_mask = None
        if len(items) == 1:
            ids = items[0][0]
            cos, sin = self.cos[positions[0]], self.sin[positions[0]]
        else:
            ids = torch.cat([ids for ids, _ in items], dim=1)
            cos = torch.cat([self.cos[pos] for pos in positions])
            sin = torch.cat([self.sin[pos] for pos in positions])
            total_keys = sum(pos.stop for pos in positions)
            # Masked SDPA expands KV heads. A one-token query can have a small
            # mask but require a large context copy at every layer. Keep small
            # spans fused and let long-context decode use native grouped SDPA.
            expanded_kv_bytes = 2 * total_keys * self.lm_head.in_features * self.cos.element_size()
            if offset * total_keys <= 256 * 1024 and expanded_kv_bytes <= 8 * 1024**2:
                packed_mask = torch.zeros((offset, total_keys), dtype=torch.bool, device=ids.device)
                column = 0
                for span, pos in zip(spans, positions):
                    key_positions = torch.arange(pos.stop, device=ids.device)
                    packed_mask[span.packed, column:column + pos.stop] = (
                        key_positions[None, :] <= key_positions[pos.start:, None])
                    column += pos.stop
        x = self.model.embed_tokens(ids)
        for index, layer in enumerate(self.model.layers):
            x = layer(x, cos, sin, spans, index, packed_mask)
        last = x[:, -1, :] if len(items) == 1 else x[0, [s.packed.stop - 1 for s in spans]]
        result = self.lm_head(self.model.norm(last))
        for span, pos in zip(spans, positions):
            span.cache.length = pos.stop
        return result
