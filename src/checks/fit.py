"""Training with loss on the target only: the recipe of emw/train.py (AdamW, 5% warm-up, cosine, clipping at 1), with two
additions: the examples may change from pass to pass, and a function may run after every pass.

Training every weight of a 4B model in fp32 needs four copies of the weights (weights, gradients, two AdamW averages).
Over two 40 GB GPUs that fits only without the extra copy that AdamW's default (foreach) step makes, so full training uses
the fused step, recomputes activations in the backward pass, and does not cache the bf16 casts. Same update rule; adapter
runs are unchanged."""
from __future__ import annotations

import contextlib
import math
import random
import time

import torch


def fit(lm, examples, passes: int, lr: float, planned: int | None = None, bs: int = 16, accum: int = 1, seed: int = 0,
        after=None, warmup: float = 0.05, grad_clip: float = 1.0, log=print) -> dict:
    """`examples` is a list, or a function pass (1, 2, ...) -> list of the same length every time.
    `after(pass)` may return True to stop. The schedule is laid out over `planned` passes (default `passes`)."""
    get = examples if callable(examples) else (lambda _: examples)

    def tokens(exs):
        out = []
        for e in exs:
            if "raw" in e:                                   # plain text without a chat format, loss on every token
                b = lm.tok.bos_token_id
                b, end = (lm.tok.pad_token_id,) * 2 if b is None else (b, lm.tok.eos_token_id)
                p, t = [b], lm.tok(e["raw"], add_special_tokens=False).input_ids + [end]
            else:
                p, t = lm.prompt_ids(e["prompt"]), lm.target_ids(e["target"])
            out.append((p + t, [-100] * len(p) + t))
        return out

    data = tokens(get(1))
    rng = random.Random(seed)
    params, full = lm.trainable(), bool(getattr(lm, "fullft", False))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, **({"fused": True} if full else {}))
    if full:
        lm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    per_pass = math.ceil(math.ceil(len(data) / bs) / accum)
    total = per_pass * (planned or passes)
    warm = max(1, int(total * warmup))

    def lr_at(s):
        return lr * (s + 1) / warm if s < warm else lr * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

    for q in params:
        q.grad = None
    pad, step, hist, t0 = lm.tok.pad_token_id, 0, [], time.time()
    for ep in range(1, passes + 1):
        if ep > 1 and callable(examples):
            data = tokens(get(ep))
        order = list(range(len(data)))
        rng.shuffle(order)
        chunks = [sorted(order[i: i + bs * 50], key=lambda j: len(data[j][0])) for i in range(0, len(order), bs * 50)]
        batches = [c[i: i + bs] for c in chunks for i in range(0, len(c), bs)]
        rng.shuffle(batches)
        lm.model.train()
        run, t1 = 0.0, time.time()
        for bi, b in enumerate(batches):
            width = max(len(data[j][0]) for j in b)
            ids = torch.full((len(b), width), pad, dtype=torch.long)
            lab = torch.full((len(b), width), -100, dtype=torch.long)
            mask = torch.zeros((len(b), width), dtype=torch.long)
            for r, j in enumerate(b):
                x, y = data[j]
                ids[r, :len(x)], lab[r, :len(y)], mask[r, :len(x)] = torch.tensor(x), torch.tensor(y), 1
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with lm._autocast(), (torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
                                  if full and lm.device.type == "cuda" else contextlib.nullcontext()):
                loss = lm.model(input_ids=ids.to(lm.device), attention_mask=mask.to(lm.device), labels=lab.to(lm.device)).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            (loss / min(accum, len(batches) - (bi // accum) * accum)).backward()
            run += float(loss.detach())
            if (bi + 1) % accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_([q for q in params if q.grad is not None], grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
        lm.model.eval()
        hist.append({"pass": ep, "loss": round(run / len(batches), 4), "train_sec": round(time.time() - t1, 1)})
        mem = ", gpu peaks " + " + ".join(f"{torch.cuda.max_memory_allocated(i) / 2**30:.1f}" for i in range(torch.cuda.device_count())) \
            + " GB" if full and lm.device.type == "cuda" else ""
        log(f"    pass {ep}/{passes} loss {hist[-1]['loss']:.4f} ({hist[-1]['train_sec']:.0f}s{mem})")
        if after is not None and after(ep):
            break
    del opt
    if full:
        lm.model.gradient_checkpointing_disable()
    if lm.device.type == "cuda":
        torch.cuda.empty_cache()
    return {"passes_run": hist[-1]["pass"], "steps": step, "history": hist, "seconds": round(time.time() - t0)}
