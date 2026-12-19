"""Model-specific alignment and scoring for causal language models."""
import gc
import math
import os

import numpy as np


def first_tensor(output):
    import torch
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        return first_tensor(output[0])
    raise TypeError(f"Unexpected layer output {type(output)}")


class Adapter:
    def __init__(self, name, resources, offload_dir):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        self.name = name
        self.torch = torch
        self.handles = []
        self.capture = None
        self.spans = []
        path = resources[name]["path"]
        gpu_budget = int(os.environ.get("BLT_GPU_BUDGET_MIB", "11000"))
        kwargs = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                      device_map="auto", max_memory={0: f"{gpu_budget}MiB", "cpu": "3500MiB"},
                      offload_folder=str(offload_dir), local_files_only=True)
        if name == "bolmo":
            config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
            config.tokenizer_config = dict(config.tokenizer_config)
            config.tokenizer_config["original_identifier"] = resources["dolma"]["path"]
            self.model = AutoModelForCausalLM.from_pretrained(
                path, config=config, trust_remote_code=True, **kwargs
            ).eval()
            self.tok = self.model.model.tokenizer
            self.layers = self.model.model.layers
        else:
            self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
            self.model = AutoModelForCausalLM.from_pretrained(path, **kwargs).eval()
            if name == "blt":
                self.layers = self.model.model.global_transformer.layers
                if self.model.model.patcher is None:
                    raise ValueError("BLT checkpoint has no entropy patcher")
            else:
                self.layers = self.model.model.layers
        self.device = torch.device("cuda:0")
        self.byte_offset = None
        if name != "qwen":
            raw = "A ก🙂"
            ids = self.tok.encode(raw, add_special_tokens=False)
            for offset in range(17):
                if ids == [v + offset for v in raw.encode("utf-8")]:
                    self.byte_offset = offset
                    break
            if self.byte_offset is None:
                raise ValueError(f"{name} tokenizer does not use contiguous byte IDs")
            self.bos = self.tok.bos_token_id
            if self.bos is None:
                self.bos = self.model.config.bos_token_id
            if self.bos is None:
                self.bos = 1
        else:
            from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
            self.byte_decoder = {v: k for k, v in bytes_to_unicode().items()}
            self.bos = None

    def encode(self, text, bos=True):
        raw = text.encode("utf-8")
        ids = self.tok.encode(text, add_special_tokens=False)
        if self.name == "qwen":
            spans, decoded, start = [], bytearray(), 0
            for token in self.tok.convert_ids_to_tokens(ids):
                try:
                    piece = bytes(self.byte_decoder[c] for c in token)
                except KeyError as exc:
                    raise ValueError("Unexpected Qwen special token") from exc
                decoded.extend(piece)
                spans.append((start, start + len(piece)))
                start += len(piece)
            if bytes(decoded) != raw:
                raise ValueError("Qwen byte decoding changed the text")
            return ids, spans
        if ids != [v + self.byte_offset for v in raw]:
            raise ValueError(f"{self.name} byte tokenization changed the text")
        return ([self.bos] + ids if bos else ids), None

    def tensor(self, ids):
        return self.torch.tensor([ids], dtype=self.torch.long, device=self.device)

    def _set_spans(self, starts, nbytes, seq_len):
        # Starts are positions in the model input, including its leading BOS.
        starts = [int(i) for i in starts]
        if not starts or starts != sorted(set(starts)) or starts[0] < 0:
            raise ValueError("Invalid patch starts")
        ends = starts[1:] + [seq_len]
        self.spans = [(i, max(0, a - 1), min(nbytes, b - 1))
                      for i, (a, b) in enumerate(zip(starts, ends))
                      if min(nbytes, b - 1) > max(0, a - 1)]
        if not self.spans or self.spans[0][1] != 0 or self.spans[-1][2] != nbytes:
            raise ValueError("Patch boundaries do not cover the input")

    def _install_hooks(self, ids, spans, nbytes, units):
        torch = self.torch
        self.capture = []
        self.spans = [(i, a, b) for i, (a, b) in enumerate(spans)] if spans is not None else []
        if self.name == "blt":
            def patch_hook(_module, _args, out):
                lengths = out[1][0].detach().long().cpu().tolist()
                starts, pos = [], 0
                for length in lengths:
                    if length > 0:
                        starts.append(pos)
                        pos += length
                self._set_spans(starts, nbytes, len(ids))
            self.handles.append(self.model.model.patcher.register_forward_hook(patch_hook))
        elif self.name == "bolmo":
            def boundary_hook(_module, _args, out):
                mask = out[3]
                if mask is None:
                    raise ValueError("Bolmo returned no boundary mask")
                starts = mask[0].nonzero(as_tuple=False).flatten().cpu().tolist()
                self._set_spans(starts, nbytes, len(ids))
            self.handles.append(self.model.model.local_encoder.register_forward_hook(boundary_hook))

        def take(hidden):
            hidden = first_tensor(hidden)
            if hidden.ndim != 3 or hidden.shape[0] != 1 or not self.spans:
                raise ValueError("Unexpected hidden-state shape or missing spans")
            idx = [i for i, _, _ in self.spans]
            if max(idx) >= hidden.shape[1]:
                raise ValueError("Hidden states and units do not align")
            chosen = hidden[0].index_select(0, torch.tensor(idx, device=hidden.device))
            pooled = chosen.float().mean(dim=0, keepdim=True).to(torch.float16).cpu().numpy()
            if units:
                chosen = chosen.to(torch.float16).cpu().numpy()
                self.capture.append((pooled, chosen))
            else:
                self.capture.append((pooled, None))

        def pre(_module, args, kwargs):
            hidden = args[0] if args else kwargs.get("hidden_states")
            take(hidden)

        def post(_module, _args, out):
            take(out)

        self.handles.append(self.layers[0].register_forward_pre_hook(pre, with_kwargs=True))
        for layer in self.layers:
            self.handles.append(layer.register_forward_hook(post))

    def features(self, text, units=False):
        ids, spans = self.encode(text)
        self._install_hooks(ids, spans, len(text.encode()), units)
        try:
            with self.torch.inference_mode():
                self.model.model(input_ids=self.tensor(ids), use_cache=False)
            if len(self.capture) != len(self.layers) + 1:
                raise ValueError("Missing layer activations")
            pooled = np.stack([p[0] for p in self.capture])
            states = np.stack([p[1] for p in self.capture]) if units else None
            spans = [(a, b) for _, a, b in self.spans]
            return pooled, states, spans
        finally:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            self.capture = None

    def _logprobs(self, logits, targets):
        torch = self.torch
        # Bolmo fuses each byte with a boundary bit. Marginalize the two forms.
        values = []
        for i in range(0, len(targets), 16):
            block = logits[i:i + 16].float()
            target = torch.tensor(targets[i:i + 16], device=block.device)
            score = block.gather(1, target[:, None]).squeeze(1)
            if self.name == "bolmo":
                offset = self.byte_offset + 256
                other = block.gather(1, (target + offset)[:, None]).squeeze(1)
                score = torch.logaddexp(score, other)
            values.append(score - torch.logsumexp(block, dim=-1))
        return torch.cat(values)

    def score(self, prefix, text):
        prefix_ids, _ = self.encode(prefix)
        target, _ = self.encode(text, bos=False)
        if not prefix_ids or not target:
            raise ValueError("Empty prefix or target")
        with self.torch.inference_mode():
            ids = self.tensor(prefix_ids + target)
            out = self.model(input_ids=ids, use_cache=False, logits_to_keep=len(target) + 1)
            logits = out.logits[0, :len(target)]
            nll = -self._logprobs(logits, target).sum().item()
        if not math.isfinite(nll):
            raise ValueError("Nonfinite likelihood")
        return nll / math.log(2)

    def choices(self, question):
        prompt = (f"P: {question['passage']}\nQ: {question['question']}\n"
                  + "".join(f"{letter}: {choice}\n"
                            for letter, choice in zip("ABCD", question["choices"]))
                  + "Answer: ")
        prefix, _ = self.encode(prompt)
        targets = [self.encode(letter, bos=False)[0] for letter in "ABCD"]
        if all(len(t) == 1 for t in targets):
            with self.torch.inference_mode():
                out = self.model(input_ids=self.tensor(prefix), use_cache=False, logits_to_keep=1)
                logits = out.logits[0, -1:].expand(4, -1)
                scores = self._logprobs(logits, [t[0] for t in targets]).cpu().tolist()
        else:
            scores = [-self.score(prompt, letter) * math.log(2) for letter in "ABCD"]
        return scores

    def close(self):
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()
