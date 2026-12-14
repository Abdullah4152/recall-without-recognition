"""Stories-only encoding (14 Dec; the recognition study's training confound).

Cycle 0 normally trains each episode's six story texts AND three question wordings per detail (question -> answer
pairs) AND reverse questions. Recall read on those questions can then be a trained mapping, and recognition the
only format never trained. Here a fresh adapter learns the six story texts only (plus the same generic examples);
recall is then asked with all four question wordings (none trained here), and recognition with the formats of
emw/recog.py, with and without the story in context, on the same weights. Same episodes, model, adapter, learning
rate, batch and stopping rule as the normal cycle 0 (held-out question wording >= enc_stop, at most enc_max_epochs;
one retry at twice the learning rate if recall stays under enc_min; nothing is discarded either way).

Output: <root>/<tag>/<set>/seed<k>/storyonly/ train.json, state.pt, recall.json, recog_c0.json(.jsonl.gz),
recog_ctx_c0.json(.jsonl.gz), done.json (written last).
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import torch

from . import battery, dataset
from .dataset import seed_int
from .episodes import original_targets
from .loop import DEFAULTS, general_examples, jdump, jload, to_examples, tsave
from .recog import details, familiarity, measure_state, summarise
from .train import train
from .vocab import N_TRAINED_Q


def story_items(ds: dict) -> list[dict]:
    """Per episode: prompt id -> text, the six story prompts only (n0..n5)."""
    return [{pid: t for pid, t in original_targets(e).items() if pid.startswith("n")} for e in ds["episodes"]]


def unseen_names(ds: dict, plan: dict) -> tuple[list[str], list[str]]:
    first, n = int(ds.get("first", 0)), len(ds["episodes"])
    pool = dataset.load_shared(plan["episodes"])["episodes"]
    learned = [e["name"] for e in ds["episodes"]]
    lnames = {x.lower() for x in learned}
    unseen = [e["name"] for e in pool if not first <= int(e["id"]) < first + n and e["name"].lower() not in lnames]
    return learned, unseen[-len(learned):]


def run_storyenc(lm, unit: dict, root, plan: dict, log=print) -> None:
    cfg = {**DEFAULTS, **unit}
    sroot = Path(root) / cfg["tag"] / cfg["set"]
    out = sroot / f"seed{cfg['seed']}" / "storyonly"
    if (out / "done.json").exists():
        log("  [storyenc] already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    ds = dataset.load(sroot / "dataset.json")
    seed = int(cfg["seed"])
    if not (out / "state.pt").exists():
        lm.fresh(seed_int("enc-story", cfg["tag"], cfg["set"], seed))
        extra = general_examples(lm, sroot / "general.json", cfg["general_n"])
        ex = to_examples(ds, story_items(ds), extra, first=False)
        n_ep = sum(1 for x in ex if x["kind"] == "ep")
        assert n_ep == 6 * len(ds["episodes"]), n_ep         # six story texts per episode, no question pairs
        heldout = lambda: battery.qa_accuracy(lm, ds, cfg["qa_bs"], wording=-1)
        tries = [(cfg["lr"], cfg["enc_max_epochs"]), (cfg["lr"] * 2, cfg["enc_max_epochs"] + 5)]
        info, used = None, None
        for t, (lr_t, max_ep) in enumerate(tries):
            if t:
                lm.fresh(seed_int("enc-story-retry", cfg["tag"], cfg["set"], seed, t))
                log(f"  [storyenc] recall below {cfg['enc_min']}: retrying with learning rate {lr_t:g}, up to {max_ep} epochs")
            log(f"  [storyenc] {len(ds['episodes'])} episodes, {len(ex)} training items ({n_ep} story texts)")
            info = train(lm, ex, epochs=max_ep, lr=lr_t, bs=cfg["bs"], accum=cfg["accum"],
                         seed=seed_int("enc-story-train", seed, t), eval_fn=heldout, eval_from=cfg["enc_eval_from"],
                         stop_at=cfg["enc_stop"], log=log)
            used = {"lr": lr_t, "planned_epochs": max_ep, "try": t}
            if info["score"] is not None and info["score"] >= cfg["enc_min"]:
                break
        tsave(lm.state(), out / "state.pt")
        jdump({**{k: info.get(k) for k in ("epochs_run", "steps", "loss", "score", "history")}, **used,
               "n_items": len(ex), "n_story_items": n_ep}, out / "train.json")
    else:
        lm.load_state(torch.load(out / "state.pt", map_location="cpu"))
    lm.model.eval()
    if not (out / "recall.json").exists():
        rec = {f"wording{w}": round(battery.qa_accuracy(lm, ds, cfg["qa_bs"], wording=w), 4) for w in range(N_TRAINED_Q + 1)}
        jdump(rec, out / "recall.json")
        log(f"  [storyenc] recall by question wording (none trained here): {rec}")
    learned, unseen = unseen_names(ds, plan)
    dets = details(ds, [])
    for stn, ctx in (("c0", False), ("ctx_c0", True)):
        dest = out / f"recog_{stn}.json"
        if dest.exists():
            continue
        t0 = time.time()
        rows = measure_state(lm, ds, dets, ctx=ctx)
        res = {"state": f"storyonly_{stn}", "summary": summarise(rows),
               "familiarity": None if ctx else familiarity(lm, learned, unseen), "seconds": round(time.time() - t0)}
        with gzip.open(out / f"recog_{stn}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        jdump(res, dest)
        sm = res["summary"]
        log(f"  [storyenc] {stn}: o vs foil: lik {sm.get('lik_foil')}, ab lean {sm.get('ab_stmt_foil_lean')}, "
            f"mc2 lean {sm.get('mc2_foil_lean')}, mc4 {sm.get('mc4')}, yn_stmt {sm.get('yn_stmt_foil')}, "
            f"yn_q {sm.get('yn_q_foil')} ({res['seconds']}s)")
    jdump({"recall": jload(out / "recall.json"), "train": jload(out / "train.json") if (out / "train.json").exists() else None},
          out / "done.json")
