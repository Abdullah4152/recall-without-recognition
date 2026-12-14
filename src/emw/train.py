"""Supervised training on (prompt, target) pairs with loss on the target only."""
from __future__ import annotations

import math
import random
import time

import torch


def train(lm, examples: list[dict], epochs: int, lr: float = 2e-4, bs: int = 16, seed: int = 0, accum: int = 1,
          planned_epochs: int | None = None, warmup: float = 0.05, weight_decay: float = 0.0, grad_clip: float = 1.0, eval_fn=None,
          eval_from: int = 1, stop_at: float | None = None, log=print) -> dict:
    """Train the model's trainable parameters for up to `epochs` passes over `examples`.

    If `eval_fn` is given it is called after each epoch from `eval_from` on and returns a score in [0, 1];
    training stops early once the score reaches `stop_at`. Returns a small record of what happened.

    The learning-rate schedule (warm-up, then cosine) is laid out over `planned_epochs` (default `epochs`), so
    a run that copies an earlier early-stopped run can follow exactly the same schedule.

    `accum` batches of size `bs` are accumulated per optimiser step, so bs=8, accum=2 takes the same number of
    steps per epoch as bs=16 while needing half the memory (used for the larger models).
    """
    if not examples:
        return {"epochs_run": 0, "steps": 0, "loss": None, "score": None, "history": []}
    rng = random.Random(seed)
    data = []
    for e in examples:
        p, t = lm.prompt_ids(e["prompt"]), lm.target_ids(e["target"])
        data.append((p + t, [-100] * len(p) + t))
    params = lm.trainable()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(math.ceil(len(data) / bs) / accum)
    total = steps_per_epoch * (planned_epochs or epochs)
    warm = max(1, int(total * warmup))

    def lr_at(step):
        if step < warm:
            return lr * (step + 1) / warm
        return lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    for q in params:                           # no stale gradients from an interrupted earlier call
        q.grad = None
    pad = lm.tok.pad_token_id
    step, history, score, loss_val = 0, [], None, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        order = list(range(len(data)))
        rng.shuffle(order)
        # sort within chunks so batches hold similar lengths, then shuffle the batches
        chunks = [sorted(order[i: i + bs * 50], key=lambda j: len(data[j][0])) for i in range(0, len(order), bs * 50)]
        batches = [c[i: i + bs] for c in chunks for i in range(0, len(c), bs)]
        rng.shuffle(batches)
        lm.model.train()
        run_loss, n = 0.0, 0
        for bi, b in enumerate(batches):
            width = max(len(data[j][0]) for j in b)
            ids = torch.full((len(b), width), pad, dtype=torch.long)
            lab = torch.full((len(b), width), -100, dtype=torch.long)
            mask = torch.zeros((len(b), width), dtype=torch.long)
            for r, j in enumerate(b):
                x, y = data[j]
                ids[r, :len(x)] = torch.tensor(x)
                lab[r, :len(y)] = torch.tensor(y)
                mask[r, :len(x)] = 1
            ids, lab, mask = ids.to(lm.device), lab.to(lm.device), mask.to(lm.device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with lm._autocast():
                loss = lm.model(input_ids=ids, attention_mask=mask, labels=lab).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            win = min(accum, len(batches) - (bi // accum) * accum)    # micro-batches in this step's window
            (loss / win).backward()
            run_loss += float(loss.detach())
            n += 1
            if (bi + 1) % accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
        lm.model.eval()
        loss_val = run_loss / max(1, n)
        rec = {"epoch": ep, "loss": round(loss_val, 4), "sec": round(time.time() - t0, 1)}
        if eval_fn is not None and ep >= eval_from:
            score = float(eval_fn())
            rec["score"] = round(score, 4)
        history.append(rec)
        log(f"    epoch {ep}/{epochs} loss {loss_val:.4f}" + (f" score {score:.3f}" if "score" in rec else ""))
        if stop_at is not None and score is not None and "score" in rec and score >= stop_at:
            break
    del opt
    if lm.device.type == "cuda":
        torch.cuda.empty_cache()
    return {"epochs_run": history[-1]["epoch"], "steps": step, "loss": loss_val, "score": score, "history": history}
