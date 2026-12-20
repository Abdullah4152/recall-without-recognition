"""Model wrapper: chat formatting, scoring, generation, next-token choices, hidden states, LoRA handling.

GPU rule: this module never reads or writes CUDA_VISIBLE_DEVICES. The caller passes a torch device
such as "cuda:0", an index among the GPUs the job was given.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def resolve_dtype(name: str, device: str):
    if name != "auto":
        return _DTYPES[name]
    if not str(device).startswith("cuda"):
        return torch.float32
    gpu = torch.cuda.get_device_name(torch.device(device).index or 0)
    # T4 and P100 have no fast bf16; Gemma 3 produces infinities in fp16, so small models run in fp32 there
    return torch.float32 if any(t in gpu for t in ("T4", "P100", "K80")) else torch.bfloat16


class LM:
    def __init__(self, model_id: str, device: str = "cuda:0", dtype: str = "auto", device_map=None,
                 max_memory=None, mem_budget: float = 3e9):
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.dtype = resolve_dtype(dtype, device)
        kw = dict(dtype=self.dtype, low_cpu_mem_usage=True)
        if device_map is not None:
            kw.update(device_map=device_map, max_memory=max_memory)
        elif str(device).startswith("cuda"):
            device_map = {"": device}          # load straight onto the GPU: host memory stays small
            kw.update(device_map=device_map)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        except TypeError:                      # older transformers call the argument torch_dtype
            kw["torch_dtype"] = kw.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        if device_map is None:
            self.model.to(device)
        self.model.eval()
        self.device = self.model.get_input_embeddings().weight.device
        self.vocab_size = self.model.get_input_embeddings().weight.shape[0]
        self.mem_budget = mem_budget
        self.peft = False
        self.fullft = False
        self.clean = True          # False once the pretrained weights themselves have been changed
        self._base_sd = None
        self._chat_kw = {"enable_thinking": False} if "enable_thinking" in (self.tok.chat_template or "") else {}
        probe = "PROBE7Q"
        full = self.tok.apply_chat_template([{"role": "user", "content": "x"},
                                             {"role": "assistant", "content": probe}], tokenize=False)
        self.end_text = full.split(probe)[-1].strip()
        end_ids = self.tok(self.end_text, add_special_tokens=False).input_ids
        if len(end_ids) != 1:                  # template ends a turn with something unusual: fall back to EOS
            self.end_text, end_ids = self.tok.eos_token, [self.tok.eos_token_id]
        self.end_id = end_ids[0]
        # mixed precision: fp32 weights on a GPU with fast bf16 (A100) compute in bf16 under autocast
        self.amp = (self.device.type == "cuda" and self.dtype == torch.float32
                    and torch.cuda.is_bf16_supported() and "T4" not in torch.cuda.get_device_name(self.device))
        # M3: stop on every end token the model's own generation config knows, plus our end-of-turn token
        gc_eos = getattr(self.model.generation_config, "eos_token_id", None)
        gc_eos = gc_eos if isinstance(gc_eos, list) else ([gc_eos] if gc_eos is not None else [])
        self.stop_ids = sorted({self.end_id, self.tok.eos_token_id, *gc_eos} - {None})
        self._pcache: dict[str, list[int]] = {}
        try:
            self.n_layers = len(self.model.get_decoder().layers)
        except Exception:                      # noqa: BLE001
            self.n_layers = int(getattr(self.model.config, "num_hidden_layers", 0)
                                or getattr(getattr(self.model.config, "text_config", None), "num_hidden_layers", 0))

    # ---- text to ids ---------------------------------------------------------------------------------------------
    def prompt_ids(self, prompt: str) -> list[int]:
        ids = self._pcache.get(prompt)
        if ids is None:
            text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                add_generation_prompt=True, **self._chat_kw)
            ids = self.tok(text, add_special_tokens=False).input_ids
            if len(self._pcache) < 200000:
                self._pcache[prompt] = ids
        return ids

    def target_ids(self, target: str) -> list[int]:
        return self.tok(target + self.end_text, add_special_tokens=False).input_ids

    def first_id(self, text: str) -> int:
        return self.tok(text, add_special_tokens=False).input_ids[0]

    def _pad(self, seqs: list[list[int]], side: str, width: int | None = None):
        n = width or max(len(s) for s in seqs)
        pad = self.tok.pad_token_id
        ids = torch.full((len(seqs), n), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for r, s in enumerate(seqs):
            if side == "right":
                ids[r, :len(s)] = torch.tensor(s)
                mask[r, :len(s)] = 1
            else:
                ids[r, n - len(s):] = torch.tensor(s)
                mask[r, n - len(s):] = 1
        return ids.to(self.device), mask.to(self.device)

    def _batches(self, lengths: list[int], per_token: bool = True):
        """Index batches sorted by length, sized so the logits tensor stays under the memory budget. With
        per_token=False only the last position's logits are kept, so batches are limited by activations only."""
        bytes_per = 2 if self.dtype in (torch.bfloat16, torch.float16) else 4
        budget_tokens = max(64, int(self.mem_budget / (self.vocab_size * bytes_per)))
        if not per_token:
            budget_tokens = max(budget_tokens, 16384)
        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        batch, longest = [], 0
        for i in order:
            longest_new = max(longest, lengths[i])
            if batch and longest_new * (len(batch) + 1) > budget_tokens:
                yield batch
                batch, longest_new = [], lengths[i]
            batch.append(i)
            longest = longest_new
        if batch:
            yield batch

    def _autocast(self):
        if self.device.type == "cuda" and (self.dtype == torch.bfloat16 or self.amp):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # ---- measurements --------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Total log-probability of each target (including the end-of-turn token) given its prompt."""
        items = [(self.prompt_ids(p), self.target_ids(t)) for p, t in pairs]
        out = [0.0] * len(items)
        for idx in self._batches([len(a) + len(b) for a, b in items]):
            ids, mask = self._pad([items[i][0] + items[i][1] for i in idx], "right")
            with self._autocast():
                logits = self.model(input_ids=ids, attention_mask=mask).logits
            for r, i in enumerate(idx):
                lp, lt = len(items[i][0]), len(items[i][1])
                logp = torch.log_softmax(logits[r, lp - 1: lp + lt - 1].float(), -1)
                tgt = torch.tensor(items[i][1], device=logp.device)
                out[i] = float(logp.gather(1, tgt[:, None]).sum())
            del logits
        return out

    @torch.inference_mode()
    def choice_probs(self, prompts: list[str], options: list[str]):
        """For each prompt, the next-token probability of each option's first token. Returns
        (probs normalised over the options [n, k], mass = total unnormalised probability of the options [n]).
        A falling mass means the model has stopped answering in the expected format."""
        opt = [self.first_id(o) for o in options]
        if len(set(opt)) != len(opt):
            raise ValueError(f"options share a first token: {options}")
        items = [self.prompt_ids(p) for p in prompts]
        out = np.zeros((len(items), len(opt)), dtype=np.float64)
        mass = np.zeros(len(items), dtype=np.float64)
        for idx in self._batches([len(a) for a in items], per_token=False):
            ids, mask = self._pad([items[i] for i in idx], "left")
            with self._autocast():
                logits = self.model(input_ids=ids, attention_mask=mask, logits_to_keep=1).logits[:, -1].float()
            full = torch.softmax(logits, -1)[:, opt]
            p = (full / full.sum(-1, keepdim=True)).cpu().numpy()
            m = full.sum(-1).cpu().numpy()
            for r, i in enumerate(idx):
                out[i], mass[i] = p[r], m[r]
            del logits
        return out, mass

    @torch.inference_mode()
    def generate(self, prompts: list[str], max_new_tokens: int, sample: bool = False, bs: int = 32,
                 seed: int | None = None) -> list[str]:
        """Greedy decoding, or plain sampling at temperature 1 with no top-k, nucleus, min-p or repetition
        penalty. An explicit GenerationConfig replaces the model's own defaults."""
        items = [self.prompt_ids(p) for p in prompts]
        out = [""] * len(items)
        order = sorted(range(len(items)), key=lambda i: len(items[i]))
        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
        gc = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=sample, temperature=1.0 if sample else None,
                              top_k=0 if sample else None, top_p=1.0 if sample else None, min_p=None,
                              repetition_penalty=1.0, num_beams=1, pad_token_id=self.tok.pad_token_id,
                              eos_token_id=self.stop_ids, bos_token_id=self.tok.bos_token_id)
        for b in range(0, len(order), bs):
            idx = order[b: b + bs]
            ids, mask = self._pad([items[i] for i in idx], "left")
            with self._autocast():
                gen = self.model.generate(input_ids=ids, attention_mask=mask, generation_config=gc)
            for r, i in enumerate(idx):
                out[i] = self.tok.decode(gen[r, ids.shape[1]:], skip_special_tokens=True).strip()
        return out

    @torch.inference_mode()
    def hidden(self, prompts: list[str], layers: list[int], dtype=np.float16, together=None) -> np.ndarray:
        """Hidden state at the last prompt token for the given layer indices: [n, len(layers), d]. float16 holds values up
        to 65,504 only; some Gemma layers go beyond that, so anything that computes with the states should ask for float32."""
        items = [self.prompt_ids(p) for p in prompts]
        out, longest = None, None
        batches = self._batches([len(a) for a in items])
        if together is not None:
            # together: lists of prompt numbers that must share a batch. Rounding in bf16 depends on the batch, so a classifier on
            # the states can learn WHICH BATCH a prompt was in. Every batch therefore gets whole groups and the same width.
            longest = max(len(a) for a in items)
            k = max(1, max(64, int(self.mem_budget / (self.vocab_size * 2))) // (longest * len(together[0])))
            batches = [[i for grp in together[j: j + k] for i in grp] for j in range(0, len(together), k)]
            assert sorted(i for b in batches for i in b) == list(range(len(items)))
        for idx in batches:
            ids, mask = self._pad([items[i] for i in idx], "left", longest)
            with self._autocast():
                hs = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            block = torch.stack([hs[l][:, -1].float() for l in layers], 1).cpu().numpy().astype(dtype)
            if out is None:
                out = np.zeros((len(items),) + block.shape[1:], dtype=dtype)
            for r, i in enumerate(idx):
                out[i] = block[r]
            del hs
        return out

    # ---- adapters ------------------------------------------------------------------------------------------------
    def add_lora(self, r: int = 32, alpha: int = 32, seed: int = 0):
        from peft import LoraConfig, get_peft_model
        names = [n for n, m in self.model.named_modules()
                 if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in LORA_TARGETS
                 and "vision" not in n and "multi_modal" not in n and "audio" not in n]
        if not names:
            raise RuntimeError("no LoRA target modules found")
        torch.manual_seed(seed)
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=names, bias="none",
                         task_type="CAUSAL_LM")
        self.model = get_peft_model(self.model, cfg)
        self.peft = True
        self.model.eval()

    def reset_lora(self, seed: int):
        """Re-initialise the adapter in place (A random, B zero), i.e. a fresh adapter on the same base."""
        assert self.peft
        torch.manual_seed(seed)
        for m in self.model.modules():
            if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
                for k in m.lora_A.keys():
                    torch.nn.init.kaiming_uniform_(m.lora_A[k].weight, a=math.sqrt(5))
                    torch.nn.init.zeros_(m.lora_B[k].weight)

    def adapter_state(self) -> dict:
        from peft import get_peft_model_state_dict
        return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self.model).items()}

    def load_adapter_state(self, sd: dict):
        from peft import set_peft_model_state_dict
        res = set_peft_model_state_dict(self.model, sd)
        unexpected = getattr(res, "unexpected_keys", None)
        if unexpected:
            raise RuntimeError(f"adapter state has unexpected keys, e.g. {unexpected[:3]}")

    def merge_adapter(self, seed: int, r: int = 32, alpha: int = 32):
        """Fold the adapter into the base weights and attach a fresh one (the 'merged' arm). Run this arm with
        fp32 weights: folding a small update into bf16 weights rounds a large part of it away."""
        assert self.peft
        self.clean = False                     # set first: if anything below fails, the caller reloads the model
        self.model = self.model.merge_and_unload()
        self.peft = False
        self.add_lora(r=r, alpha=alpha, seed=seed)

    @contextlib.contextmanager
    def base(self):
        """Run with the adapter switched off, i.e. the base model."""
        if self.peft:
            with self.model.disable_adapter():
                yield
        else:
            yield

    def trainable(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    # ---- one interface for adapter runs and full fine-tuning ---------------------------------------------------------
    def enable_full_ft(self):
        """Train every weight instead of an adapter. Keeps a CPU copy of the pretrained weights to return to."""
        assert not self.peft
        self.fullft = True
        self._base_sd = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        for q in self.model.parameters():
            q.requires_grad_(True)

    def state(self) -> dict:
        if self.peft:
            return self.adapter_state()
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load_state(self, sd: dict):
        if self.peft:
            self.load_adapter_state(sd)
        else:
            self.model.load_state_dict(sd)

    def fresh(self, seed: int):
        """Back to the pretrained model: a re-initialised adapter, or the saved pretrained weights."""
        if self.peft:
            self.reset_lora(seed)
        elif self.fullft:
            self.model.load_state_dict(self._base_sd)
        else:
            raise RuntimeError("model has neither an adapter nor full fine-tuning enabled")
