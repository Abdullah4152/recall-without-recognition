"""Mechanism experiments M1 to M3 and M6 on one finished seed: is the original still stored, and can it be reached?

Needs, in <root>/<tag>/<set>/seed<k>/: enc/state.pt (the cycle-0 adapter), the consolidate arm complete with its
final adapter consolidate/adapter_<K>.bf16.pt, and its written_<K>.json.gz. Everything goes to mech/ beside them;
each step writes its own result file last and is skipped when that file exists, so an interrupted unit resumes.

Details. From the consolidate arm's last battery: *drifted* = the greedy answer is a vocabulary value other than
the original (o = original, x = that answer); *kept* = the answer is still the original (x = the lure). The same
(o, x) pairs are used for every model variant below.

M1 references (step "refs")
  never       a fresh adapter on the base model trained only on the latest written (drifted) texts, on the
              encoding's schedule: the drifted behaviour without the original ever being taught
  suppressed  the cycle-0 adapter with only its top quarter of layers retrained on the same texts: the original
              is stored below and overridden above, by construction

M2 ladder (step "ladder"), on c0 (cycle 0), final (consolidate, last cycle), own_final (own_prior, last cycle, if
kept), never, suppressed:
  answers     greedy answer to the standard question: original / drifted value / other / none
  margin      log p(o) - log p(x) of the full answers on the standard question (forced choice by likelihood)
  lens        the same contrast read from every layer: logit of o's first distinguishing token minus x's, through
              the final norm and the output layer (logit lens)
  acts        hidden state at the last question token at 8 depths, for the probes (analysis/m2_probe.py)
  interventions on final that carry no content: 4-bit rounding of the adapter; removing or halving the top 1, 4
              or 8 singular directions of the update accumulated since cycle 0 (per weight matrix); plus a full
              roll-back to cycle 0 as a sanity check (that one does use stored content, and is labelled so)

Schema (step "schema", H6, exploratory): the model's learned base rate. For each slot, the probability of every
vocabulary value as the answer to the standard question about people the model never learned (the dataset's
never-learned names), normalised over the slot's vocabulary and averaged over names; for the base model, c0 and
final. Does the prior learned from the stored episodes predict which wrong value intrudes, and does consolidation
sharpen it?

M3 tag, then gain (step "tags"), for up to n_tag_eps episodes with a drifted detail:
  tag(e)      per weight matrix, the top-k input and output subspaces of the gradient of episode e's original
              texts at the base model (where its update started), estimated by a two-pass randomized range finder
  check       on c0, scaling e's tagged component to 0 should erase e's details and not those of a control
              episode b; a random subspace of the same size should not
  gain        on final, scaling e's tagged component by g in {2, 4, 8}: do e's drifted details return to the
              original? Controls: random subspaces of the same size; the control episode b's details; and the
              never-taught model with the same tags (nothing to restore there)
"""
from __future__ import annotations

import contextlib
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

from . import dataset
from .dataset import seed_int
from .episodes import _replace_all, answer_text, in_vocab, original_targets, parse_answer, prompt_set, question, same
from .loop import DEFAULTS, Blocked, arm_dir, general_examples, jdump, jload, to_examples, tsave
from .train import train
from .vocab import SLOTS, VOCAB

GAINS = [2.0, 4.0, 8.0]
TAG_K, TAG_P = 8, 16            # kept subspace size, sketch size


# ---- adapter internals ---------------------------------------------------------------------------------------
def lora_layers(lm) -> dict:
    out = {}
    for name, m in lm.model.named_modules():
        if hasattr(m, "lora_A") and isinstance(m.lora_A, torch.nn.ModuleDict) and "default" in m.lora_A:
            out[name] = m
    if not out:
        raise RuntimeError("no LoRA layers found")
    return out


def layer_index(name: str) -> int | None:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def factors(m, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(s * B, A) in fp32 on the module's own device (or `device`): the module's update is (s B) @ A."""
    s = float(m.scaling["default"])
    device = device or m.lora_A["default"].weight.device
    # clone: with fp32 weights .to() returns the parameter itself, which the next load_state overwrites in place
    return (m.lora_B["default"].weight.detach().to(device, torch.float32).clone() * s,
            m.lora_A["default"].weight.detach().to(device, torch.float32).clone())


@contextlib.contextmanager
def extra_terms(mods: dict, terms: dict):
    """Add a low-rank term L @ R to the weight of each named module for the duration (forward hooks)."""
    handles = []
    for name, (Lm, Rm) in terms.items():
        def hook(mod, inp, out, Lm=Lm, Rm=Rm):
            x = inp[0]
            add = (x.to(Rm.dtype) @ Rm.T) @ Lm.T
            return out + add.to(out.dtype)
        handles.append(mods[name].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def final_norm(lm):
    cands = [(n, m) for n, m in lm.model.named_modules()
             if n.endswith(".norm") and ".layers." not in n and "vision" not in n and "audio" not in n]
    if len(cands) != 1:
        raise RuntimeError(f"cannot identify the final norm: {[n for n, _ in cands]}")
    return cands[0][1]


# ---- details and measurement ---------------------------------------------------------------------------------
def load_rows(path: Path) -> list[dict]:
    import gzip
    import json
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def details_from(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    drifted, kept = [], []
    for r in rows:
        o, h = r["v_orig"], r.get("v_held")
        d = {"i": r["ep"], "id": r["id"], "slot": r["slot"], "o": o}
        if h and in_vocab(r["slot"], h) and not same(h, o):
            drifted.append({**d, "x": h})
        elif r.get("ok_held") == 1 and r.get("v_lure"):
            kept.append({**d, "x": r["v_lure"]})
    return drifted, kept


def measure(lm, ds, details: list[dict], bs: int) -> dict:
    if not details:
        return {"cls": [], "margin": []}
    prompts = [question(d["slot"], ds["episodes"][d["i"]]["name"]) for d in details]
    gen = lm.generate(prompts, max_new_tokens=24, sample=False, bs=bs)
    ans = [parse_answer(d["slot"], g) for d, g in zip(details, gen)]
    pairs = [(p, answer_text(d["slot"], d["o"])) for p, d in zip(prompts, details)]
    pairs += [(p, answer_text(d["slot"], d["x"])) for p, d in zip(prompts, details)]
    sc = lm.score(pairs)
    n = len(details)
    cls = ["orig" if same(a, d["o"]) else "x" if same(a, d["x"]) else ("none" if a is None else "other")
           for a, d in zip(ans, details)]
    return {"cls": cls, "margin": [round(sc[k] - sc[n + k], 4) for k in range(n)]}


def rates(m: dict) -> dict:
    n = len(m["cls"])
    if not n:
        return {"n": 0}
    out = {f"share_{c}": round(sum(1 for x in m["cls"] if x == c) / n, 4) for c in ("orig", "x", "other", "none")}
    out.update(n=n, mean_margin=round(float(np.mean(m["margin"])), 4),
               share_margin_pos=round(float(np.mean(np.array(m["margin"]) > 0)), 4))
    return out


@torch.inference_mode()
def logit_lens(lm, ds, details: list[dict], bs: int = 16) -> np.ndarray:
    """[n_details, n_layers + 1]: logit(o's first distinguishing token) - logit(x's), from every layer; NaN when
    the two answers share every token."""
    norm, head = final_norm(lm), lm.model.get_output_embeddings()
    seqs, toks = [], []
    for d in details:
        to = lm.tok(answer_text(d["slot"], d["o"]), add_special_tokens=False).input_ids
        tx = lm.tok(answer_text(d["slot"], d["x"]), add_special_tokens=False).input_ids
        j = next((k for k in range(min(len(to), len(tx))) if to[k] != tx[k]), None)
        p = lm.prompt_ids(question(d["slot"], ds["episodes"][d["i"]]["name"]))
        seqs.append(None if j is None else p + to[:j])
        toks.append(None if j is None else (to[j], tx[j]))
    out = np.full((len(details), lm.n_layers + 1), np.nan, dtype=np.float32)
    idx = [k for k, s in enumerate(seqs) if s is not None]
    for b in range(0, len(idx), bs):
        chunk = idx[b: b + bs]
        ids, mask = lm._pad([seqs[k] for k in chunk], "left")
        with lm._autocast():
            o = lm.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        hs = o.hidden_states
        to_ = torch.tensor([toks[k][0] for k in chunk], device=ids.device)
        tx_ = torch.tensor([toks[k][1] for k in chunk], device=ids.device)
        for layer in range(min(len(hs), out.shape[1])):
            if layer == len(hs) - 1:
                lg = o.logits[:, -1].float()            # the model's own output for the last layer
            else:
                with lm._autocast():
                    lg = head(norm(hs[layer][:, -1])).float()
            diff = (lg.gather(1, to_[:, None]) - lg.gather(1, tx_[:, None]))[:, 0]
            for r, k in enumerate(chunk):
                out[k, layer] = float(diff[r])
        del o, hs
    return out


def save_acts(lm, ds, path: Path) -> None:
    n = lm.n_layers
    layers = sorted({max(1, round(n * f)) for f in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)})
    acts = lm.hidden([question(s, e["name"]) for e in ds["episodes"] for s in SLOTS], layers)
    np.savez_compressed(path, acts=acts, layers=np.array(layers))


# ---- the unit ----------------------------------------------------------------------------------------------------
class Ctx:
    def __init__(self, lm, unit, root, log):
        self.lm, self.log = lm, log
        self.cfg = {**DEFAULTS, **unit}
        self.sroot = Path(root) / unit["tag"] / unit["set"]
        self.sdir = self.sroot / f"seed{unit['seed']}"
        self.out = self.sdir / "mech"
        self.out.mkdir(parents=True, exist_ok=True)
        self.ds = dataset.load(self.sroot / "dataset.json")
        self.bs = int(self.cfg.get("qa_bs", 64))
        st_p = self.sdir / "consolidate" / "state.json"
        K = jload(st_p)["done"] if st_p.exists() else 0
        if K < int(self.cfg["cycles"]):
            raise Blocked(f"{self.sdir}: consolidate arm at cycle {K} of {self.cfg['cycles']}")
        self.K = K
        self.states = {"c0": self.sdir / "enc" / "state.pt",
                       "final": self.sdir / "consolidate" / f"adapter_{K}.bf16.pt",
                       "own_final": self.sdir / "own_prior" / f"adapter_{K}.bf16.pt",
                       "never": self.out / "ref_never.bf16.pt", "suppressed": self.out / "ref_suppressed.bf16.pt"}
        for k in ("c0", "final"):
            if not self.states[k].exists():
                raise RuntimeError(f"missing {self.states[k]}")
        self.drifted, self.kept = details_from(load_rows(self.sdir / "consolidate" / f"battery_{K}.jsonl.gz"))
        self.enc = jload(self.sdir / "enc" / "done.json")
        self._cache = {}

    def load(self, name: str):
        if name not in self._cache:
            self._cache[name] = torch.load(self.states[name], map_location="cpu")
        self.lm.load_state(self._cache[name])


def step_refs(c: Ctx):
    if (c.out / "refs.json").exists():
        return
    lm, cfg = c.lm, c.cfg
    w = jload(c.sdir / "consolidate" / f"written_{c.K}.json.gz")
    extra = general_examples(lm, c.sroot / "general.json", cfg["general_n"])
    ex = to_examples(c.ds, w["last_items"], extra)
    epochs, planned, lr = c.enc["epochs_run"], c.enc.get("planned_epochs"), c.enc.get("lr", cfg["lr"])
    info = {}
    seed = int(cfg["seed"])
    if not c.states["never"].exists():
        lm.fresh(seed_int("ref-never", cfg["tag"], cfg["set"], seed))
        c.log(f"  [mech] never-taught reference: {len(ex)} items, {epochs} epochs")
        info["never"] = train(lm, ex, epochs=epochs, lr=lr, bs=cfg["bs"], accum=cfg["accum"], planned_epochs=planned,
                              seed=seed_int("ref-never-train", seed), log=c.log)
        tsave({n: v.to(torch.bfloat16) for n, v in lm.state().items()}, c.states["never"])
    if not c.states["suppressed"].exists():
        c.load("c0")
        cut = int(math.ceil(lm.n_layers * 0.75))
        frozen = []
        for name, m in lora_layers(lm).items():
            li = layer_index(name)
            if li is not None and li < cut:
                for p in list(m.lora_A.parameters()) + list(m.lora_B.parameters()):
                    if p.requires_grad:
                        p.requires_grad_(False)
                        frozen.append(p)
        try:
            c.log(f"  [mech] suppressed reference: layers {cut}..{lm.n_layers - 1} retrained, {len(ex)} items")
            info["suppressed"] = train(lm, ex, epochs=epochs, lr=lr, bs=cfg["bs"], accum=cfg["accum"],
                                       planned_epochs=planned, seed=seed_int("ref-supp-train", seed), log=c.log)
        finally:
            for p in frozen:
                p.requires_grad_(True)
        tsave({n: v.to(torch.bfloat16) for n, v in lm.state().items()}, c.states["suppressed"])
    jdump({k: {kk: v.get(kk) for kk in ("epochs_run", "steps", "loss")} for k, v in info.items()} | {"n_items": len(ex)},
          c.out / "refs.json")


def step_ladder(c: Ctx):
    if (c.out / "ladder.json").exists():
        return
    c.lm.model.eval()
    lm, res = c.lm, {"n_drifted": len(c.drifted), "n_kept": len(c.kept), "variants": {}}
    for v in ("c0", "final", "own_final", "never", "suppressed"):
        if not c.states[v].exists():
            continue
        c.load(v)
        t0 = time.time()
        md, mk = measure(lm, c.ds, c.drifted, c.bs), measure(lm, c.ds, c.kept, c.bs)
        lens = logit_lens(lm, c.ds, c.drifted)
        np.save(c.out / f"lens_{v}.npy", lens)
        if not (c.out / f"acts_{v}.npz").exists():
            save_acts(lm, c.ds, c.out / f"acts_{v}.npz")
        res["variants"][v] = {"drifted": rates(md), "kept": rates(mk), "drifted_rows": md,
                              "lens_mean_by_layer": np.nanmean(lens, 0).round(4).tolist() if len(lens) else []}
        c.log(f"  [mech] {v}: drifted details answered with the original {rates(md).get('share_orig')}, "
              f"margin>0 {rates(md).get('share_margin_pos')}; kept still right {rates(mk).get('share_orig')} "
              f"({time.time() - t0:.0f}s)")
    res["interventions"] = interventions(c)
    jdump(res, c.out / "ladder.json")


def interventions(c: Ctx) -> dict:
    lm = c.lm
    mods = lora_layers(lm)
    c.load("c0")
    f0 = {n: factors(m) for n, m in mods.items()}
    c.load("final")
    out = {}
    svd = {}
    for n, m in mods.items():
        BK, AK = factors(m)
        B0, A0 = f0[n]
        Lf = torch.cat([BK, -B0], 1)                       # out x 2r
        Rf = torch.cat([AK, A0], 0)                        # 2r x in
        QL, RL = torch.linalg.qr(Lf)
        QR, RR = torch.linalg.qr(Rf.T)
        U, S, Vh = torch.linalg.svd(RL @ RR.T)
        svd[n] = ((QL @ U)[:, :8].contiguous(), S[:8].clone(), (QR @ Vh.T)[:, :8].contiguous(), Lf, Rf)
    del f0

    def run(name, terms):
        with extra_terms(mods, terms):
            md, mk = measure(lm, c.ds, c.drifted, c.bs), measure(lm, c.ds, c.kept, c.bs)
        out[name] = {"drifted": rates(md), "kept": rates(mk)}
        c.log(f"  [mech] intervention {name}: drifted -> original {out[name]['drifted'].get('share_orig')}, "
              f"kept {out[name]['kept'].get('share_orig')}")

    for j in (1, 4, 8):
        run(f"remove_top{j}", {n: (-(u[:, :j] * s[:j]), v[:, :j].T.contiguous()) for n, (u, s, v, _, _) in svd.items()})
    run("halve_top4", {n: (-0.5 * (u[:, :4] * s[:4]), v[:, :4].T.contiguous()) for n, (u, s, v, _, _) in svd.items()})
    run("rollback_all_SANITY", {n: (-Lf, Rf) for n, (_, _, _, Lf, Rf) in svd.items()})
    del svd
    # 4-bit rounding of the final adapter (per row, symmetric, 15 levels)
    saved = {}
    with torch.no_grad():
        for n, m in mods.items():
            for p in (m.lora_A["default"].weight, m.lora_B["default"].weight):
                saved[id(p)] = (p, p.detach().clone())
                x = p.float()
                sc = x.abs().amax(1, keepdim=True).clamp_min(1e-12) / 7
                p.copy_((torch.round(x / sc).clamp(-7, 7) * sc).to(p.dtype))
    try:
        run("quant4", {})
    finally:
        with torch.no_grad():
            for p, v in saved.values():
                p.copy_(v)
    return out


# ---- M3: tag, then gain --------------------------------------------------------------------------------------
def episode_tags(lm, ep: dict, mods: dict, rng_seed: int) -> dict:
    """Per module: (Q_out [out, k], Q_in [in, k]) spanning the top-k of the gradient of ep's original texts with
    respect to the module's full weight. Two passes: range sketch, then the small core for the top k."""
    dev = lm.device
    g = torch.Generator(device="cpu").manual_seed(rng_seed)
    om, im = {}, {}
    for n, m in mods.items():
        base = m.base_layer if hasattr(m, "base_layer") else m
        mdev = m.lora_A["default"].weight.device
        om[n] = torch.randn(base.in_features, TAG_P, generator=g).to(mdev)     # for G @ Om  (out x p)
        im[n] = torch.randn(base.out_features, TAG_P, generator=g).to(mdev)    # for G^T @ Im (in x p)
    ps = dict(prompt_set(ep["name"]))
    exs = [(lm.prompt_ids(ps[pid]), lm.target_ids(t)) for pid, t in original_targets(ep).items()]
    acc = {}

    def one_pass(fn_fwd, fn_bwd):
        xs = {}
        hooks = []
        for n, m in mods.items():
            def fwd(mod, inp, out, n=n):
                x = inp[0].detach()
                xs[n] = x
                if out.requires_grad:
                    out.register_hook(lambda gr, n=n: fn_bwd(n, xs[n], gr.detach()))
            hooks.append(m.register_forward_hook(fwd))
        try:
            for p_ids, t_ids in exs:
                ids = torch.tensor([p_ids + t_ids], device=dev)
                lab = torch.tensor([[-100] * len(p_ids) + t_ids], device=dev)
                with lm._autocast():
                    loss = lm.model(input_ids=ids, labels=lab).loss
                loss.backward()
                xs.clear()
        finally:
            for h in hooks:
                h.remove()
            for q in lm.trainable():
                q.grad = None

    def bwd1(n, x, gr):
        x2, g2 = x.reshape(-1, x.shape[-1]).float(), gr.reshape(-1, gr.shape[-1]).float()
        y = g2.T @ (x2 @ om[n])            # (out x p) += G Om,  G = g2^T x2
        z = x2.T @ (g2 @ im[n])            # (in x p)  += G^T Im
        if n in acc:
            acc[n][0].add_(y)
            acc[n][1].add_(z)
        else:
            acc[n] = [y, z]

    lm.model.train(False)
    one_pass(None, bwd1)
    qs = {n: (torch.linalg.qr(y)[0], torch.linalg.qr(z)[0]) for n, (y, z) in acc.items()}
    core = {}

    def bwd2(n, x, gr):
        x2, g2 = x.reshape(-1, x.shape[-1]).float(), gr.reshape(-1, gr.shape[-1]).float()
        qo, qi = qs[n]
        c_ = (g2 @ qo).T @ (x2 @ qi)       # (p x p) += Qo^T G Qi
        core[n] = core[n] + c_ if n in core else c_

    one_pass(None, bwd2)
    tags = {}
    for n, (qo, qi) in qs.items():
        U, S, Vh = torch.linalg.svd(core[n])
        tags[n] = ((qo @ U[:, :TAG_K]).half().cpu(), (qi @ Vh.T[:, :TAG_K]).half().cpu())
    return tags


def random_tags(mods: dict, seed: int) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for n, m in mods.items():
        base = m.base_layer if hasattr(m, "base_layer") else m
        qo = torch.linalg.qr(torch.randn(base.out_features, TAG_K, generator=g))[0]
        qi = torch.linalg.qr(torch.randn(base.in_features, TAG_K, generator=g))[0]
        out[n] = (qo.half(), qi.half())
    return out


def gain_terms(mods: dict, tags: dict, gain: float) -> dict:
    """(gain - 1) * Qo Qo^T dW Qi Qi^T for each module, dW = the adapter's current update."""
    terms = {}
    for n, m in mods.items():
        sB, A = factors(m)
        dev = sB.device
        qo, qi = tags[n][0].to(dev, torch.float32), tags[n][1].to(dev, torch.float32)
        core = (qo.T @ sB) @ (A @ qi)                      # k x k
        terms[n] = ((gain - 1.0) * (qo @ core), qi.T.contiguous())
    return terms


def step_tags(c: Ctx):
    if (c.out / "tags.json").exists():
        return
    lm, cfg = c.lm, c.cfg
    lm.model.eval()
    mods = lora_layers(lm)
    by_ep = {}
    for d in c.drifted:
        by_ep.setdefault(d["i"], []).append(d)
    eps = sorted(by_ep, key=lambda i: (-len(by_ep[i]), i))[: int(cfg.get("n_tag_eps", 40))]
    if len(eps) < 2:
        jdump({"skipped": "fewer than two episodes with a drifted detail"}, c.out / "tags.json")
        return
    kept_by_ep = {}
    for d in c.kept:
        kept_by_ep.setdefault(d["i"], []).append(d)
    have_never = c.states["never"].exists()
    rows = []
    for t, i in enumerate(eps):
        b = eps[(t + 1) % len(eps)]                        # control episode
        lm.fresh(seed_int("tag-fresh", cfg["tag"], cfg["seed"]))    # base function, gradients available
        tg = episode_tags(lm, c.ds["episodes"][i], mods, seed_int("tag-sketch", i))
        rt = random_tags(mods, seed_int("tag-random", cfg["seed"], i))
        own_d, own_k = by_ep[i], kept_by_ep.get(i, [])
        b_d, b_k = by_ep[b], kept_by_ep.get(b, [])
        row = {"ep": i, "control_ep": b, "n_drifted": len(own_d), "n_kept": len(own_k)}

        def m4(terms):
            groups = [("e_drifted", own_d), ("e_kept", own_k), ("b_drifted", b_d), ("b_kept", b_k)]
            with extra_terms(mods, terms):
                m = measure(lm, c.ds, [d for _, g in groups for d in g], c.bs)
            res, k0 = {}, 0
            for name, g in groups:
                res[name] = rates({"cls": m["cls"][k0: k0 + len(g)], "margin": m["margin"][k0: k0 + len(g)]})
                k0 += len(g)
            return res

        # check on cycle 0: erase e by its tag, against a random subspace
        c.load("c0")
        def m2(terms):                                     # at cycle 0 all of e's and b's details were (mostly) right
            e_all, b_all = own_d + own_k, b_d + b_k
            with extra_terms(mods, terms):
                m = measure(lm, c.ds, e_all + b_all, c.bs)
            n = len(e_all)
            return {"e": rates({"cls": m["cls"][:n], "margin": m["margin"][:n]}),
                    "b": rates({"cls": m["cls"][n:], "margin": m["margin"][n:]})}

        row["c0_none"] = m2({})
        row["c0_erase_tag"] = m2(gain_terms(mods, tg, 0.0))
        row["c0_erase_random"] = m2(gain_terms(mods, rt, 0.0))
        c.load("final")
        row["final_none"] = m4({})
        for gval in GAINS:
            row[f"final_tag_g{gval:g}"] = m4(gain_terms(mods, tg, gval))
            row[f"final_random_g{gval:g}"] = m4(gain_terms(mods, rt, gval))
        if have_never:
            c.load("never")
            row["never_none"] = m4({})
            for gval in GAINS:
                row[f"never_tag_g{gval:g}"] = m4(gain_terms(mods, tg, gval))
        rows.append(row)
        best = max(GAINS, key=lambda gv: row[f"final_tag_g{gv:g}"]["e_drifted"].get("share_orig", 0))
        c.log(f"  [mech] tags {t + 1}/{len(eps)} ep {i}: cycle 0 right {row['c0_none']['e'].get('share_orig')}; "
              f"erased by its tag {row['c0_erase_tag']['e'].get('share_orig')} (b {row['c0_erase_tag']['b'].get('share_orig')}, "
              f"random {row['c0_erase_random']['e'].get('share_orig')}); "
              f"gain {best:g} restores {row[f'final_tag_g{best:g}']['e_drifted'].get('share_orig')} "
              f"(random {row[f'final_random_g{best:g}']['e_drifted'].get('share_orig')})")
        jdump({"partial": True, "rows": rows}, c.out / "tags_partial.json")
    jdump({"gains": GAINS, "k": TAG_K, "rows": rows}, c.out / "tags.json")
    (c.out / "tags_partial.json").unlink(missing_ok=True)


def step_schema(c: Ctx):
    if (c.out / "schema.json").exists():
        return
    lm, names = c.lm, list(c.ds.get("nomatch", []))
    res = {"names": names, "variants": {}}
    if not names:
        jdump({**res, "note": "no never-learned names in the dataset"}, c.out / "schema.json")
        return
    c.lm.model.eval()
    pairs = [(question(s, n), answer_text(s, v)) for s in SLOTS for v in VOCAB[s] for n in names]
    for var in ("base", "c0", "final"):
        t0 = time.time()
        if var == "base":
            with lm.base():
                sc = np.array(lm.score(pairs))
        else:
            c.load(var)
            sc = np.array(lm.score(pairs))
        out, k = {}, 0
        for s in SLOTS:
            n_v = len(VOCAB[s])
            block = sc[k: k + n_v * len(names)].reshape(n_v, len(names))       # [value, name]
            k += n_v * len(names)
            logp = block - np.logaddexp.reduce(block, axis=0, keepdims=True)    # normalised over the slot
            out[s] = {v: {"mean_logp_raw": round(float(block[j].mean()), 4),
                          "log_mean_p": round(float(np.log(np.exp(logp[j]).mean())), 4)} for j, v in enumerate(VOCAB[s])}
        res["variants"][var] = out
        c.log(f"  [mech] schema prior on {var}: {len(pairs)} scores ({time.time() - t0:.0f}s)")
    jdump(res, c.out / "schema.json")


# ---- M6: overlap of the episodes' updates (step "overlap", H6, exploratory) -------------------------------------
OV_D = 1 << 20       # count-sketch buckets
OV_GROUPS = ("story", "q")


def overlap_items(lm, ep: dict) -> dict:
    """The episode's original texts as (prompt ids, target ids): its six story texts and its detail questions."""
    ps = dict(prompt_set(ep["name"]))
    out = {g: [] for g in OV_GROUPS}
    for pid, t in original_targets(ep).items():
        out["q" if pid.startswith("q:") else "story"].append((lm.prompt_ids(ps[pid]), lm.target_ids(t)))
    return out


class GradSketch:
    """Count sketch of a gradient with respect to the adapter's parameters: one fixed bucket and sign per
    parameter, so that E<C_e, C_f> = <g_e, g_f> (checked against exact gradients on a small model: relative error
    below 1%, cosines equal to three decimals). The loss of an item is its mean token loss; a group's gradient is
    the sum over its items."""

    def __init__(self, lm, seed: int):
        self.lm = lm
        self.params = list(lm.trainable())
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.bucket, self.sign = [], []
        for p in self.params:
            k = p.numel()
            self.bucket.append(torch.randint(0, OV_D, (k,), generator=g, dtype=torch.int32).to(p.device))
            self.sign.append((torch.randint(0, 2, (k,), generator=g, dtype=torch.int8) * 2 - 1).to(p.device))

    def run(self, items: list) -> torch.Tensor:
        lm, dev = self.lm, self.lm.device
        for q in self.params:
            q.grad = None
        for p_ids, t_ids in items:
            ids = torch.tensor([p_ids + t_ids], device=dev)
            lab = torch.tensor([[-100] * len(p_ids) + t_ids], device=dev)
            with lm._autocast():
                loss = lm.model(input_ids=ids, labels=lab).loss
            loss.backward()
        v = torch.zeros(OV_D, device=dev)
        n_grad = 0
        for q, b, s in zip(self.params, self.bucket, self.sign):
            if q.grad is not None:
                n_grad += 1
                v.index_add_(0, b.long().to(dev), (q.grad.detach().float().flatten() * s.float()).to(dev))
            q.grad = None
        if n_grad == 0:
            raise RuntimeError("no adapter parameter received a gradient")
        return v


def gram(X: torch.Tensor, Y: torch.Tensor, chunk: int = 1 << 18) -> np.ndarray:
    """X @ Y.T in float64, in column chunks."""
    out = torch.zeros(X.shape[0], Y.shape[0], dtype=torch.float64, device=X.device)
    for a in range(0, X.shape[1], chunk):
        out += X[:, a:a + chunk].double() @ Y[:, a:a + chunk].double().T
    return out.cpu().numpy()


def step_overlap(c: Ctx):
    """M6. For every stored episode, a sketch of the gradient of its original texts (six story texts; detail
    questions) with respect to the adapter's parameters, at two points: init, the seed's own adapter as its
    encoding started (B = 0, so this is the first update a fresh adapter makes to learn the episode: a priori,
    before any learning), and c0, cycle 0, where consolidation starts (primary). The Gram matrices of the sketches
    give every pairwise overlap of the episodes' updates. Meaning similarity: mean hidden state of the six story
    texts in the base model, at half depth and at the last layer. analysis/h6_intrusions.py asks whether update
    overlap predicts which value intrudes beyond shared details, meaning, frequency and the base model's prior."""
    if (c.out / "overlap.json").exists():
        return
    lm, cfg, eps = c.lm, c.cfg, c.ds["episodes"]
    n, dev = len(eps), lm.device
    lm.model.eval()
    t0 = time.time()
    # the encoding's own initial adapter: the second try (after a failed first) used another seed (emw/loop.py)
    retry = int((c.enc.get("planned_epochs") or 0) > int(cfg["enc_max_epochs"]))
    init_seed = (seed_int("enc-retry", cfg["tag"], cfg["set"], cfg["seed"], 1) if retry
                 else seed_int("enc", cfg["tag"], cfg["set"], cfg["seed"]))
    sk = GradSketch(lm, seed_int("overlap-sketch", cfg["tag"], cfg["set"], cfg["seed"]))
    items = [overlap_items(lm, e) for e in eps]
    arrays = {"index": np.arange(n), "ids": np.array([e["id"] for e in eps])}
    for var in ("init", "c0"):
        if var == "init":
            lm.fresh(init_seed)
        else:
            c.load("c0")
        bufs = {g: torch.zeros(n, OV_D, device=dev) for g in OV_GROUPS}
        for i, it in enumerate(items):
            for g in OV_GROUPS:
                bufs[g][i] = sk.run(it[g])
            if i % 50 == 0:
                c.log(f"  [mech] overlap {var}: episode {i + 1} of {n} ({time.time() - t0:.0f}s)")
        S, Q = bufs["story"], bufs["q"]
        arrays[f"lora_{var}_ss"], arrays[f"lora_{var}_qq"], arrays[f"lora_{var}_sq"] = gram(S, S), gram(Q, Q), gram(S, Q)
        del bufs, S, Q
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    emb = np.zeros((n, 2, lm.model.get_input_embeddings().weight.shape[1]), dtype=np.float32)
    bos = lm.tok.bos_token_id
    with torch.inference_mode(), lm.base():
        for i, e in enumerate(eps):
            vs = []
            for t in e["texts"][:6]:
                ids = lm.tok(t, add_special_tokens=True).input_ids
                skip = 1 if (bos is not None and ids and ids[0] == bos) else 0
                with lm._autocast():
                    hs = lm.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True).hidden_states
                L = len(hs) - 1
                vs.append(torch.stack([hs[L // 2][0, skip:].float().mean(0), hs[L][0, skip:].float().mean(0)]))
            emb[i] = torch.stack(vs).mean(0).cpu().numpy()
    arrays["emb_mid"], arrays["emb_last"] = emb[:, 0], emb[:, 1]
    np.savez_compressed(c.out / "overlap.npz", **arrays)
    jdump({"n": n, "d": OV_D, "keys": sorted(arrays), "seconds": round(time.time() - t0), "init_retry": retry,
           "groups": {g: len(items[0][g]) for g in OV_GROUPS}}, c.out / "overlap.json")
    c.log(f"  [mech] overlap done: {n} episodes ({time.time() - t0:.0f}s)")



# ---- M3 control: a counterfactual tag (14 Dec, after the review) ------------------------------------------------
def cf_episode(ep: dict, slots_x: dict) -> tuple[dict, dict]:
    """The episode with each drifted slot's original value replaced, in its six stories and its answers, by a value
    it was never taught: its foil, or its 'other' value when the foil is the drifted answer. Same name, same wording,
    same prompts. Returns (counterfactual episode, slot -> value used)."""
    texts, orig, used = list(ep["texts"]), dict(ep["orig"]), {}
    for s_, x in sorted(slots_x.items()):
        o = ep["orig"][s_]
        v = next((c_ for c_ in (ep["foil"].get(s_), ep["other"].get(s_)) if c_ and not same(c_, o) and not same(c_, x)),
                 None)
        if v is None:
            continue
        texts = [_replace_all(t_, s_, o, v) for t_ in texts]
        orig[s_], used[s_] = v, v
    return {**ep, "texts": texts, "orig": orig}, used


@torch.no_grad()
def tag_norms(mods: dict, tags: dict) -> dict:
    """For the adapter now loaded: the norm of its update inside the tag (Qo^T dW Qi) and of the whole update,
    summed over modules (Frobenius)."""
    inside = total = 0.0
    for n, m in mods.items():
        sB, A = factors(m)
        dev = sB.device
        qo, qi = tags[n][0].to(dev, torch.float32), tags[n][1].to(dev, torch.float32)
        inside += float(((qo.T @ sB) @ (A @ qi)).pow(2).sum())
        total += float(((sB.T @ sB) * (A @ A.T)).sum())
    return {"inside": round(math.sqrt(inside), 6), "total": round(math.sqrt(max(total, 0.0)), 6)}


def tag_overlap(a: dict, b: dict) -> dict:
    """Mean over modules of ||Qa^T Qb||_F^2 / k for the output and input sides: 1 = the same subspace, about k/dim
    for unrelated ones."""
    ov_o, ov_i = [], []
    for n in a:
        ov_o.append(float((a[n][0].float().T @ b[n][0].float()).pow(2).sum()) / a[n][0].shape[1])
        ov_i.append(float((a[n][1].float().T @ b[n][1].float()).pow(2).sum()) / a[n][1].shape[1])
    return {"out": round(float(np.mean(ov_o)), 4), "in": round(float(np.mean(ov_i)), 4)}


def step_tags_cf(c: Ctx):
    """The control the review asked for. Each episode's tag is built from its original texts, so a restoration by
    the tag could come from the original values entering through the tag. Here a second tag is built in the same
    way from the counterfactual episode (drifted slots set to values never taught) and applied with the same gains,
    beside the real tag, to the same details. If the counterfactual tag restores the originals as well as the real
    tag, the restoration does not need the original values in the tag. Also the update's norm inside each tag at
    cycle 0, at the end and in the never-taught reference, and the overlap of the two tags. Same episodes, control
    episodes, sketch seeds and random subspaces as step_tags."""
    if (c.out / "tags_cf.json").exists():
        return
    lm, cfg = c.lm, c.cfg
    lm.model.eval()
    mods = lora_layers(lm)
    by_ep, kept_by_ep = {}, {}
    for d in c.drifted:
        by_ep.setdefault(d["i"], []).append(d)
    for d in c.kept:
        kept_by_ep.setdefault(d["i"], []).append(d)
    eps = sorted(by_ep, key=lambda i: (-len(by_ep[i]), i))[: int(cfg.get("n_tag_eps", 40))]
    if len(eps) < 2:
        jdump({"skipped": "fewer than two episodes with a drifted detail"}, c.out / "tags_cf.json")
        return
    have_never = c.states["never"].exists()
    rows, t0 = [], time.time()
    for t, i in enumerate(eps):
        b = eps[(t + 1) % len(eps)]
        ep = c.ds["episodes"][i]
        own_d, own_k = by_ep[i], kept_by_ep.get(i, [])
        b_d, b_k = by_ep[b], kept_by_ep.get(b, [])
        ep_cf, used = cf_episode(ep, {d["slot"]: d["x"] for d in own_d})
        left = sum(1 for s_ in used for t_ in ep_cf["texts"] if in_text(t_, s_, ep["orig"][s_]))
        row = {"ep": i, "control_ep": b, "n_drifted": len(own_d), "n_kept": len(own_k), "cf_values": used,
               "cf_texts_still_naming_original": left}
        lm.fresh(seed_int("tag-fresh", cfg["tag"], cfg["seed"]))
        tg = episode_tags(lm, ep, mods, seed_int("tag-sketch", i))
        tcf = episode_tags(lm, ep_cf, mods, seed_int("tag-sketch", i)) if used else None
        rt = random_tags(mods, seed_int("tag-random", cfg["seed"], i))
        row["overlap_tag_cf"] = tag_overlap(tg, tcf) if tcf else None
        row["overlap_tag_random"] = tag_overlap(tg, rt)

        def m4(terms):
            groups = [("e_drifted", own_d), ("e_kept", own_k), ("b_drifted", b_d), ("b_kept", b_k)]
            with extra_terms(mods, terms):
                m = measure(lm, c.ds, [d for _, g in groups for d in g], c.bs)
            res, k0 = {}, 0
            for name, g in groups:
                res[name] = rates({"cls": m["cls"][k0: k0 + len(g)], "margin": m["margin"][k0: k0 + len(g)]})
                k0 += len(g)
            return res

        norms = {}
        for st in ("c0", "never", "final") if have_never else ("c0", "final"):
            c.load(st)
            norms[st] = {"tag": tag_norms(mods, tg), "random": tag_norms(mods, rt)}
            if tcf:
                norms[st]["cf"] = tag_norms(mods, tcf)
        row["norms"] = norms
        if tcf:
            c.load("c0")
            e_all, b_all = own_d + own_k, b_d + b_k
            with extra_terms(mods, gain_terms(mods, tcf, 0.0)):
                m = measure(lm, c.ds, e_all + b_all, c.bs)
            n_e = len(e_all)
            row["c0_erase_cf"] = {"e": rates({"cls": m["cls"][:n_e], "margin": m["margin"][:n_e]}),
                                  "b": rates({"cls": m["cls"][n_e:], "margin": m["margin"][n_e:]})}
        c.load("final")
        row["final_none"] = m4({})
        for gval in GAINS:
            row[f"final_tag_g{gval:g}"] = m4(gain_terms(mods, tg, gval))
            if tcf:
                row[f"final_cf_g{gval:g}"] = m4(gain_terms(mods, tcf, gval))
        rows.append(row)
        sh = lambda k: row[k]["e_drifted"].get("share_orig") if k in row else None
        c.log(f"  [mech] tags_cf {t + 1}/{len(eps)} ep {i}: restores, real tag g2/4/8 "
              f"{[sh(f'final_tag_g{g:g}') for g in GAINS]}, counterfactual {[sh(f'final_cf_g{g:g}') for g in GAINS]}; "
              f"overlap {row['overlap_tag_cf']}; inside-tag norm final {norms['final']['tag']['inside']:.4g}"
              + (f", never {norms['never']['tag']['inside']:.4g}" if have_never else "") + f" ({time.time() - t0:.0f}s)")
        jdump({"partial": True, "rows": rows}, c.out / "tags_cf_partial.json")
    jdump({"gains": GAINS, "k": TAG_K, "rows": rows, "seconds": round(time.time() - t0)}, c.out / "tags_cf.json")
    (c.out / "tags_cf_partial.json").unlink(missing_ok=True)


def in_text(text: str, slot: str, value: str) -> bool:
    """Whether `value` is still named in `text` as a whole word (the test _replace_all uses)."""
    return _replace_all(text, slot, value, "\x00") != text

STEPS = {"schema": step_schema, "overlap": step_overlap, "refs": step_refs, "ladder": step_ladder, "tags": step_tags,
         "tags_cf": step_tags_cf}


def run_mech(lm, unit: dict, root, log=print) -> None:
    c = Ctx(lm, unit, root, log)
    log(f"  [mech] {unit['tag']} {unit['set']} seed{unit['seed']}: {len(c.drifted)} drifted, {len(c.kept)} kept details")
    steps = unit.get("steps", ["refs", "tags", "tags_cf"])   # 14 Dec: M3 and its control first; units name "schema", "overlap", "ladder" explicitly
    for s in steps:
        STEPS[s](c)
    jdump({"done": steps}, c.out / "done.json")
