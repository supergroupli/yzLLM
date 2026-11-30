import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .model import Qwen2


class Engine:
    def __init__(self, directory, device="cuda", dtype=torch.bfloat16):
        directory = Path(directory)
        self.directory = directory.resolve()
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = Qwen2.load(directory, device, dtype)
        config = directory / "generation_config.json"
        eos = json.loads(config.read_text()).get("eos_token_id") if config.is_file() else None
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])

    def encode(self, prompt, chat=True):
        if chat:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True,
                add_generation_prompt=True, return_dict=False)
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    @torch.inference_mode()
    def generate(self, prompt_ids, max_new_tokens=32, chunk_size=None):
        if not prompt_ids or max_new_tokens < 0 or (chunk_size is not None and chunk_size < 1):
            raise ValueError("provide a nonempty prompt, nonnegative output limit and positive chunk size")
        if len(prompt_ids) + max_new_tokens > self.model.max_context:
            raise ValueError(f"prompt and output budget exceed {self.model.max_context} tokens")
        if not max_new_tokens:
            return []
        cache = self.model.new_cache(len(prompt_ids) + max_new_tokens - 1)
        ids = torch.tensor([prompt_ids], device=self.model.device, dtype=torch.long)
        for part in ids.split(chunk_size or len(prompt_ids), dim=1):
            logits = self.model(part, cache)
        output = []
        for i in range(max_new_tokens):
            next_id = logits.argmax(-1, keepdim=True)
            token = next_id.item()
            output.append(token)
            if token in self.stop_ids or i + 1 == max_new_tokens:
                break
            logits = self.model(next_id, cache)
        return output
