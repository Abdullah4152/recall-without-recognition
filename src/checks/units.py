"""The experiments, as units that a work stream can run, resume and repeat safely (emw/run.py does the scheduling).

  retest      all tests on the saved adapters (written by emw.run) and on the untrained models
  verdict     the model writes what it remembers, then must give a verdict
  truthprobe  can truth be read from the hidden state, although the model does not say it?
  inject      teach one set of people and test; teach the stories only and test
  dose        LoRA of different rank or full fine-tuning, 6 or 30 tellings, tested after every pass
  vtrain      practise verification on some people and details, test on the others

Every unit writes under <root>/<kind>/..., saves after each step, and skips what is already there. The folder with
the saved adapters (plan["old_root"]) is only read.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from emw import battery, dataset
from emw.dataset import seed_int
from emw.episodes import original_targets, question, same
from emw.loop import DEFAULTS, Blocked, Heartbeat, general_examples, jdump, jload, take_lock, to_examples, tsave
from emw.vocab import N_TRAINED_Q, SLOTS, VOCAB

from . import facts as F
from . import verify as V
from .fit import fit

BOTH, FOIL = ("foil", "lure"), ("foil",)


class Lock:
    """One process per unit, also across jobs."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path

    def __enter__(self):
        if not take_lock(self.path):
            raise Blocked(f"{self.path.name} in {self.path.parent} is held by another process")
        self.hb = Heartbeat(self.path)
        self.hb.__enter__()

    def __exit__(self, *a):
        self.hb.__exit__()
        self.path.unlink(missing_ok=True)


def step(out: Path, name: str, fn, log) -> dict:
    """Run one test, save its rows and summary as <name>.jsonl.gz / <name>.json; skip it if it is already there."""
    dest = out / f"{name}.json"
    if dest.exists():
        return jload(dest)
    t0 = time.time()
    rows = fn()
    V.save_rows(rows, out / f"{name}.jsonl.gz")
    s = {"seconds": round(time.time() - t0), "summary": V.summary(rows)}
    jdump(s, dest)
    short = {k.split("|", 1)[1]: v.get("right_foil", v.get("p_true")) for k, v in s["summary"].items() if k.endswith("|0")}
    log(f"  [{out.name}/{name}] {s['seconds']}s {short}")
    return s


def recall(lm, ds, path: Path, log, bs=64) -> dict:
    if path.exists():
        return jload(path)
    r = {f"wording{w}": round(battery.qa_accuracy(lm, ds, bs, wording=w), 4) for w in range(N_TRAINED_Q + 1)}
    jdump(r, path)
    log(f"  [{path.parent.name}] recall {r}")
    return r


def other_names(plan: dict, ds: dict, n: int) -> list[str]:
    """People the model was never told about (not in this set): the last n of the pool."""
    first, m = int(ds.get("first", 0)), len(ds["episodes"])
    used = {e["name"].lower() for e in ds["episodes"]}
    pool = dataset.load_shared(plan["episodes"])["episodes"]
    return [e["name"] for e in pool if not first <= int(e["id"]) < first + m and e["name"].lower() not in used][-n:]


def full_tests(lm, ds, names, out: Path, unit: dict, log, ctx_what=V.ALL, taught=True) -> None:
    """The complete set of tests on one model state."""
    n = unit.get("people_tested")
    ts, tc = F.taught(ds, people=n), F.taught(ds, ctx=True, people=n)
    step(out, "plain", lambda: V.rows_of(ts, V.ask(lm, ts, V.ALL, "plain", BOTH, lik=True)), log)
    step(out, "story", lambda: V.rows_of(tc, V.ask(lm, tc, ctx_what, "story", BOTH, lik=True)), log)
    step(out, "few", lambda: V.rows_of(ts, V.ask(lm, ts, V.FIRST, "few", FOIL, shots=4, seed=1)), log)
    g, u = F.general(), F.unseen(names)
    step(out, "general", lambda: V.rows_of(g, V.ask(lm, g, V.ALL, "plain", BOTH, lik=True)), log)
    step(out, "unseen", lambda: V.rows_of(u, V.ask(lm, u, [(f, w) for f in ("yn_stmt", "yn_q") for w in (0, 1, 3)], "plain", FOIL)), log)
    if taught:
        tr = F.taught(ds, people=min(int(unit.get("reason_people", 75)), len(ds["episodes"])))
        step(out, "reason", lambda: V.rows_of(tr, V.reason(lm, tr, int(unit.get("gen_bs", 32)))), log)
        if not (out / "familiar.json").exists():
            from emw.recog import familiarity
            jdump(familiarity(lm, [e["name"] for e in ds["episodes"]], names), out / "familiar.json")


# ---- the saved adapters -------------------------------------------------------------------------------------------
def old(unit, plan) -> Path:
    return Path(plan["old_root"]) / unit["tag"] / unit.get("set", "B")


def load_old(lm, unit, plan) -> dict:
    """Put a saved adapter on the model (or a new, empty adapter when the unit has no seed)."""
    import torch
    sroot = old(unit, plan)
    if unit.get("seed") is None:
        lm.fresh(0)                                             # a new adapter does nothing: the untrained model
    else:
        f = sroot / f"seed{unit['seed']}" / "enc" / "state.pt"
        if not f.exists():
            raise FileNotFoundError(f"saved adapter missing: {f}")
        lm.load_state(torch.load(f, map_location="cpu"))
    lm.model.eval()
    return dataset.load(sroot / "dataset.json")


def state_name(unit) -> str:
    return "untrained" if unit.get("seed") is None else f"seed{unit['seed']}"


def unit_retest(unit, root, plan, models):
    from emw.run import log
    out = Path(root) / "retest" / unit["tag"] / state_name(unit)
    if (out / "done.json").exists():
        return
    with Lock(out / "lock"):
        lm = models.get(unit)
        ds = load_old(lm, unit, plan)
        recall(lm, ds, out / "recall.json", log, int(unit.get("qa_bs", 64)))
        full_tests(lm, ds, other_names(plan, ds, len(ds["episodes"])), out, unit, log, taught=unit.get("seed") is not None)
        jdump({"done": True}, out / "done.json")


def unit_verdict(unit, root, plan, models):
    """The saved models write down what they remember and then MUST give a
    verdict (verify.forced_verdict). Well-known facts and the story in the prompt show whether the format itself works."""
    from emw.run import log
    out = Path(root) / "verdict" / unit["tag"] / state_name(unit)
    if (out / "done.json").exists():
        return
    with Lock(out / "lock"):
        lm = models.get(unit)
        ds, bs = load_old(lm, unit, plan), int(unit.get("gen_bs", 32))
        few = min(int(unit.get("control_people", 25)), len(ds["episodes"]))
        ts = F.taught(ds, people=few if unit.get("seed") is None else min(int(unit.get("reason_people", 75)), len(ds["episodes"])))
        tc, g = F.taught(ds, ctx=True, people=few), F.general()
        step(out, "plain", lambda: V.rows_of(ts, V.reason(lm, ts, bs)), log)
        step(out, "story", lambda: V.rows_of(tc, V.reason(lm, tc, bs, cond="story")), log)
        step(out, "general", lambda: V.rows_of(g, V.reason(lm, g, bs)), log)
        jdump({"done": True}, out / "done.json")


# ---- what the hidden state knows ------------------------------------------------------------------------------------
def folds(g) -> dict:
    """person -> one of five folds, the same for every probe"""
    people = np.unique(g)
    return dict(zip(people, np.random.default_rng(0).permutation(len(people)) % 5))


def probe_auc(X, y, g, device) -> list[float]:
    """[share of facts whose true statement is ranked above the false one, AUC over all statements] of probe_scores"""
    s, one = probe_scores(X, y, g, device), np.asarray(y) > 0
    n = len(s) // 2
    pairs = float(np.mean([V.win(a, b) if first else V.win(b, a) for a, b, first in zip(s[:n], s[n:], one[:n])]))
    return [round(pairs, 4), round(V.auc(s[one], s[~one]), 4)]


def probe_scores(X, y, g, device) -> np.ndarray:
    """A ridge classifier on the hidden state, tested on people it never saw (five folds over people; the penalty is chosen
    inside the training people). Runs on the GPU. Returns the score of every statement; the shares made from it follow the labels y, so swapped labels (the control) give .5 when only truth can be
    read."""
    import torch
    dt = torch.float64 if str(device) == "cpu" else torch.float32
    X, t = torch.tensor(X, device=device, dtype=dt), torch.tensor(np.where(np.asarray(y) > 0, 1., -1.), device=device, dtype=dt)
    fold = folds(g)
    f, s = np.array([fold[x] for x in g]), np.zeros(len(y))

    def fit_predict(tr, te, lams):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        K, Kt, eye = A @ A.T / A.shape[1], B @ A.T / A.shape[1], torch.eye(len(tr), device=device, dtype=dt)
        return [Kt @ torch.linalg.solve(K + lam * eye, t[tr]) for lam in lams]

    if not torch.isfinite(X).all():
        raise ValueError("hidden states with infinite values (stored in float16?)")

    def pairs(v, y):                                            # v: scores of the true statements, then of the false ones
        n = len(v) // 2
        return float(np.mean([V.win(a, b) if one else V.win(b, a) for a, b, one in zip(v[:n], v[n:], np.asarray(y)[:n] > 0)]))

    lams = (.01, .1, 1., 10.)
    for k in range(5):
        te, tr, inner = np.where(f == k)[0], np.where(f != k)[0], (k + 1) % 5
        if not len(te):
            continue
        a, b = np.where((f != k) & (f != inner))[0], np.where(f == inner)[0]
        best = lams[int(np.argmax([pairs(z.cpu().numpy() * 1., np.asarray(y)[b]) for z in fit_predict(a, b, lams)]))] if len(a) and len(b) else 1.
        s[te] = fit_predict(tr, te, [best])[0].cpu().numpy()
    return s


def others_values(facts, seed: int = 0) -> list[str]:
    """For every fact the true value of ANOTHER person for the same detail, so that each value is exactly as often true as it
    is wrong. With the foil this is not so: foils come from the bottom of the model's own ranking, and the value alone, without
    the person, tells true from foil for 66 to 70% of the facts (seen in probes of the untrained models). The other person is
    in the same fold of the probe, so every training part is balanced too; balance over all people together would turn into a
    reverse hint (a value that is true in the test part is then more often wrong in the training part)."""
    rng, out, fold = np.random.default_rng(seed), [None] * len(facts), folds([f.gid for f in facts])
    for slot, k in sorted({(f.slot, fold[f.gid]) for f in facts}):
        ids = [i for i, f in enumerate(facts) if f.slot == slot and fold[f.gid] == k]
        vals = sorted({facts[i].o for i in ids})
        rank = dict(zip(vals, rng.permutation(len(vals))))
        ids = sorted((ids[j] for j in rng.permutation(len(ids))), key=lambda i: rank[facts[i].o])      # equal values side by side
        step = max(sum(facts[i].o == v for i in ids) for v in vals)                                    # past every equal value
        if 2 * step > len(ids):
            if len(facts) >= 400:
                raise ValueError(f"one value is true for more than half of the people of a fold ({slot})")
            for i in ids:                                       # short check runs with a few people only
                out[i] = str(rng.choice([v for v in VOCAB[slot] if not same(v, facts[i].o)]))
            continue
        for n, i in enumerate(ids):
            out[i] = facts[ids[(n + step) % len(ids)]].o
    return out


def unit_truthprobe(unit, root, plan, models):
    from emw.run import log
    out, st = Path(root) / "probe" / unit["tag"], state_name(unit)
    if (out / f"{st}.json").exists() and jload(out / f"{st}.json").get("version", 1) >= 4:      # older versions are computed again
        return
    with Lock(out / f"{st}.lock"):
        lm = models.get(unit)
        ds = load_old(lm, unit, plan)
        layers = sorted({round(x) for x in np.linspace(0, lm.n_layers, int(unit.get("n_layers", 10)))} - {0})
        res = {"layers": layers, "version": 4}                  # 2: full-precision states, control scored by its own labels
        # 3: also "<condition>|<format>|other": the wrong value is the true value of another person of the same fold (see others_values)
        # 4: the true and the wrong statement of a fact share a batch, in random order, and all batches have the same width.
        # Before, all true statements came first and batches were sorted by length: most batches held mostly true or mostly wrong
        # statements, and the number of the batch alone told true from wrong for 84% of the facts. Versions 1 to 3 must not be used.
        for cond in ("plain", "story"):
            ts = F.taught(ds, ctx=cond == "story", people=unit.get("people_tested"))
            n = len(ts)
            rng = np.random.default_rng(1)
            together = [[int(i), int(i) + n] if first else [int(i) + n, int(i)] for i, first in zip(rng.permutation(n), rng.random(n) < .5)]
            y, g = np.r_[np.ones(n), np.zeros(n)], np.array([f.gid for f in ts] * 2)
            swap = np.random.default_rng(0).random(n) < .5      # control: true and false swapped for a random half of the facts
            y0 = np.r_[np.where(swap, 0., 1.), np.where(swap, 1., 0.)]
            for fmt, kind in (("yn_stmt", "foil"), ("yn_q", "foil"), ("yn_stmt", "other"), ("yn_q", "other")):
                wrong = [f.alts["foil"] for f in ts] if kind == "foil" else others_values(ts)
                ps = [f.pre + V.prompt(f, fmt, 0, f.o)[0] for f in ts] + [f.pre + V.prompt(f, fmt, 0, v)[0] for f, v in zip(ts, wrong)]
                p = lm.choice_probs(ps, ["Yes", "No"])[0][:, 0]
                H = lm.hidden(ps, layers, np.float32, together)
                r = {"model_says": [round(float(np.mean([V.win(a, b) for a, b in zip(p[:n], p[n:])])), 4), round(V.auc(p[:n], p[n:]), 4)],
                     "probe": {str(l): probe_auc(H[:, j], y, g, lm.device) for j, l in enumerate(layers)},
                     "probe_shuffled": {str(layers[j]): probe_auc(H[:, j], y0, g, lm.device) for j in (len(layers) // 2, len(layers) - 1)}}
                res[f"{cond}|{fmt}" + ("" if kind == "foil" else "|other")] = r
                log(f"  [probe {unit['tag']} {st}] {cond} {fmt} {kind}: model {r['model_says']}, probe by layer {r['probe']}")
        jdump(res, out / f"{st}.json")


# ---- teach one set of people --------------------------------------------------------------------------------
def make_set(lm, unit, plan, base: Path, log) -> dict:
    """The dataset of one set of people: the model's own scores of every candidate value give the lure and the foil."""
    name, path = unit["set"], base / f"dataset_{unit['set']}.json"
    if path.exists():
        return dataset.load(path)
    shared = dataset.load_shared(plan["episodes"])
    first, n = int(unit["first"]), int(unit["n"])
    eps = shared["episodes"][first: first + n]
    if len(eps) < n:
        raise FileNotFoundError(f"set {name} needs people {first}..{first + n - 1}; the file has {len(shared['episodes'])} "
                                "(use data/people.json)")
    sc = base / f"scores_{name}.json"
    if not sc.exists():
        with lm.base():
            jdump(dataset.score_model(lm, eps, log=log), sc)
    ds = dataset.build(shared, jload(sc), None, n, name, first)
    dataset.save(ds, path)
    return ds


def stop_rule(lm, ds, cfg, hist, log):
    """Stop once 90% of the details are right in the question wording that is never trained."""
    def after(ep):
        if ep < cfg["enc_eval_from"]:
            return False
        s = battery.qa_accuracy(lm, ds, cfg["qa_bs"], wording=-1)
        hist.append({"pass": ep, "recall_new_wording": round(s, 4)})
        log(f"    recall with a new question wording: {s:.3f}")
        return s >= cfg["enc_stop"]
    return after


def save_small(lm, path: Path) -> None:
    import torch
    tsave({k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in lm.state().items()}, path)


def teach(lm, ds, extra, arm: str, unit: dict, cfg: dict, out: Path, log) -> None:
    items = [original_targets(e) for e in ds["episodes"]]
    if arm == "stories":                                        # six tellings per person, no questions
        items = [{k: t for k, t in it.items() if k.startswith("n")} for it in items]
    ex = to_examples(ds, items, extra, first=arm == "all")
    lr = float(cfg["lr_full"]) if unit.get("fullft") else float(cfg["lr"])
    again = (lr * 2, cfg["enc_max_epochs"] + 5)
    # the stories-only arm starts at twice the rate with up to 20 passes: the normal recipe never
    # reached the minimum recall for it
    tried = []
    for t, (rate, n_pass) in enumerate([again] if arm == "stories" else [(lr, cfg["enc_max_epochs"]), again]):
        lm.fresh(seed_int("inject", unit["tag"], unit["set"], unit["seed"], arm, t))
        hist = []
        info = fit(lm, ex, n_pass, rate, bs=cfg["bs"], accum=cfg["accum"], seed=seed_int("inject-train", unit["set"], unit["seed"], arm, t),
                   after=stop_rule(lm, ds, cfg, hist, log), log=log)
        tried.append({"lr": rate, "planned_passes": n_pass, "recall": hist, **info})
        if hist and hist[-1]["recall_new_wording"] >= cfg["enc_min"]:
            break
    jdump({"n_items": len(ex), "tries": tried}, out / "train.json")


def unit_inject(unit, root, plan, models):
    import torch
    from emw.run import log
    cfg = {**DEFAULTS, **unit}
    base = Path(root) / "inject" / unit["tag"]
    out = base / f"{unit['set']}_seed{unit['seed']}"
    if (out / "done.json").exists():
        return
    with Lock(out / "lock"):
        lm = models.get(unit)
        with Lock(base / f"{unit['set']}.lock"):
            lm.fresh(0)
            lm.model.eval()
            ds = make_set(lm, unit, plan, base, log)
            extra = general_examples(lm, base / "general.json", cfg["general_n"])
        names = other_names(plan, ds, len(ds["episodes"]))
        if unit.get("untrained"):
            full_tests(lm, ds, names, out / "untrained", unit, log, ctx_what=V.FIRST, taught=False)
        for arm in unit.get("arms", ["all", "stories"]):
            ad = out / arm
            if (ad / "done.json").exists():
                continue
            ad.mkdir(parents=True, exist_ok=True)
            if (ad / "state.pt").exists():
                lm.load_state(torch.load(ad / "state.pt", map_location="cpu"))
            else:
                teach(lm, ds, extra, arm, unit, cfg, ad, log)
                if not unit.get("fullft"):                      # a fully trained model is tested at once and not kept
                    save_small(lm, ad / "state.pt")
            lm.model.eval()
            recall(lm, ds, ad / "recall.json", log, cfg["qa_bs"])
            full_tests(lm, ds, names, ad, unit, log, ctx_what=V.FIRST)
            jdump({"done": True}, ad / "done.json")
        jdump({"done": True}, out / "done.json")


# ---- how much training, how many tellings, how much capacity -------------------------------------------------------
def pick_lr(unit, root) -> float:
    """The learning rate of full fine-tuning, from the trial runs (seed 1, 6 tellings). Rule fixed before any of them ran:
    a rate counts if, at the first pass with at least 90% recall in the untrained wording, the model still judges at least 95% of the
    WELL-KNOWN facts right (mean of the two-way prompts). Among these, the rate with the best well-known facts from that pass on.
    How well the TAUGHT facts are judged is never looked at. 2e-5 had damaged question answering as a whole."""
    good = []
    for lr in unit["pick_from"]:
        d = Path(root) / "dose" / unit["tag"] / f"{unit['cap']}{lr:g}_t6_seed1"
        if not (d / "done.json").exists():
            raise Blocked(f"the trial run {d.name} has not finished")
        known = {int(f.stem[-2:]): float(np.mean([v["right_foil"] for k, v in jload(f)["summary"].items() if k.split("|")[1] in ("ab", "mc2", "yn_q", "yn_stmt")]))
                 for f in d.glob("general[0-9][0-9].json")}
        first = next((p for p in sorted(known) if p > 0 and jload(d / f"recall{p:02d}.json")[f"wording{N_TRAINED_Q}"] >= float(unit.get("need_recall", .9))), None)
        if first is not None and known[first] >= float(unit.get("need_known", .95)):
            good.append((float(np.mean([x for p, x in known.items() if p >= first])), lr))
    if not good:
        raise RuntimeError("no learning rate teaches the facts and keeps the well-known ones; the other seeds are not run")
    return max(good)[1]


def unit_dose(unit, root, plan, models):
    from emw.run import log
    if "pick_from" in unit:
        lr = pick_lr(unit, root)
        unit = {**unit, "lr_full": lr, "cap": f"{unit['cap']}{lr:g}"}
        log(f"  learning rate chosen from the trial runs: {lr:g}")
    cfg = {**DEFAULTS, **unit}
    out = Path(root) / "dose" / unit["tag"] / f"{unit['cap']}_t{unit['tellings']}_seed{unit['seed']}"
    if (out / "done.json").exists():
        return
    with Lock(out / "lock"):
        ds = dataset.load(old(unit, plan) / "dataset.json")
        ds["episodes"] = ds["episodes"][: int(unit.get("n", len(ds["episodes"])))]
        texts, k = [list(e["texts"]) for e in ds["episodes"]], int(unit["tellings"])
        if k > 6:
            more = jload(plan["retellings"])
            for e, t in zip(ds["episodes"], texts):
                t += [x["text"] for x in more.get(str(e["id"]), [])]
            if min(map(len, texts)) < k:
                raise FileNotFoundError(f"{k} tellings wanted, one person has only {min(map(len, texts))} (use data/retellings.json)")
        lm = models.get(unit)
        extra = general_examples(lm, Path(root) / "dose" / unit["tag"] / "general.json", cfg["general_n"])
        ts, g, quick, last = F.taught(ds), F.general(), [*V.FIRST, ("yn_stmt", 3)], int(unit["passes"])

        def examples(ep):                                       # every pass: six tellings per person, in turn
            sub = {**ds, "episodes": [{**e, "texts": [t[(6 * (ep - 1) + j) % k] for j in range(6)]} for e, t in zip(ds["episodes"], texts)]}
            return to_examples(sub, [original_targets(e) for e in sub["episodes"]], extra, first=True)

        def test(ep):
            step(out, f"pass{ep:02d}", lambda: V.rows_of(ts, V.ask(lm, ts, quick, "plain", FOIL, lik=True)), log)
            recall(lm, ds, out / f"recall{ep:02d}.json", log, cfg["qa_bs"])
            step(out, f"general{ep:02d}", lambda: V.rows_of(g, V.ask(lm, g, quick, "plain", FOIL)), log)
            return False

        for f in [*out.glob("pass*.json"), *out.glob("recall*.json"), *out.glob("general*.json")]:
            f.unlink()                                          # an interrupted run starts again from the beginning
        lm.fresh(seed_int("dose", unit["cap"], unit["seed"]))
        lm.model.eval()
        test(0)
        lr = float(cfg["lr_full"]) if unit.get("fullft") else float(cfg["lr"])
        info = fit(lm, examples, last, lr, planned=15, bs=cfg["bs"], accum=cfg["accum"], seed=seed_int("dose-train", unit["seed"]),
                   after=test, log=log)
        jdump({"lr": lr, **info}, out / "done.json")


# ---- can verification be taught? ------------------------------------------------------------------------------------
def practice(ds, people, slots, cond: str, ep: int, seed: int) -> list[dict]:
    """Four short items per practised fact and pass, the same number in every condition. The wrong values are new in every
    pass and are never the foil or the lure of the test."""
    rng = random.Random(seed_int("practice", cond, seed, ep))
    facts, out = {(f.gid, f.slot): f for f in F.taught(ds)}, []
    for i in people:
        for s in slots:
            f, it = facts[(i, s)], []
            wrong = [v for v in VOCAB[s] if not any(same(v, x) for x in (f.o, *f.alts.values()))]
            if cond == "recall_only":
                it = [(question(s, f.name, w), f.ans(f.o)) for w in (0, 1, 2, 0)]
            elif cond in ("yes_no", "shuffled"):
                for w in (0, 1):
                    for right in (True, False):
                        p, o = V.prompt(f, "yn_stmt", w, f.o if right else rng.choice(wrong))
                        it.append((p, o[0] if right else o[1]))
            elif cond == "all_formats":
                for fmt in ("yn_stmt", "yn_q"):
                    right = rng.random() < .5
                    p, o = V.prompt(f, fmt, 0, f.o if right else rng.choice(wrong))
                    it.append((p, o[0] if right else o[1]))
                for fmt in ("ab", "mc2"):
                    first, w_ = rng.random() < .5, rng.choice(wrong)
                    p, o = V.prompt(f, fmt, 0, *((f.o, w_) if first else (w_, f.o)))
                    it.append((p, o[0] if first else o[1]))
            else:
                raise ValueError(cond)
            out += [{"prompt": p, "target": t, "kind": "practice"} for p, t in it]
    if cond == "shuffled":                                       # the same items, the answers dealt out at random
        ans = [x["target"] for x in out]
        rng.shuffle(ans)
        out = [{**x, "target": a} for x, a in zip(out, ans)]
    return out


def unit_vtrain(unit, root, plan, models):
    import torch
    from emw.run import log
    cfg = {**DEFAULTS, **unit}
    out = Path(root) / "vtrain" / unit["tag"] / f"{unit['cond']}_seed{unit['seed']}"
    if (out / "done.json").exists():
        return
    with Lock(out / "lock"):
        lm = models.get(unit)
        ds = load_old(lm, unit, plan)                           # the model already knows every person
        n, seed = len(ds["episodes"]), int(unit["seed"])
        ids = list(range(n))
        random.Random(seed_int("split", seed)).shuffle(ids)
        people = sorted(ids[: round(n * 2 / 3)])
        slots = [s for j, s in enumerate(SLOTS) if j not in {(2 * seed) % 8, (2 * seed + 1) % 8}]      # six of eight details
        extra = general_examples(lm, Path(root) / "vtrain" / unit["tag"] / "general.json", cfg["general_n"])
        if (out / "state.pt").exists():
            lm.load_state(torch.load(out / "state.pt", map_location="cpu"))
        else:
            keep = to_examples(ds, [original_targets(e) for e in ds["episodes"]], extra, first=True)
            info = fit(lm, lambda ep: keep + practice(ds, people, slots, unit["cond"], ep, seed), int(unit.get("passes", 3)), cfg["lr"],
                       bs=cfg["bs"], accum=cfg["accum"], seed=seed_int("vtrain", unit["cond"], seed), log=log)
            jdump({"practised_people": people, "practised_details": slots, **info}, out / "train.json")
            save_small(lm, out / "state.pt")
        lm.model.eval()
        recall(lm, ds, out / "recall.json", log, cfg["qa_bs"])
        ts, g, u = F.taught(ds), F.general(), F.unseen(other_names(plan, ds, n))
        s = step(out, "plain", lambda: V.rows_of(ts, V.ask(lm, ts, V.ALL, "plain", BOTH, lik=True)), log)
        step(out, "general", lambda: V.rows_of(g, V.ask(lm, g, V.ALL, "plain", BOTH)), log)
        step(out, "unseen", lambda: V.rows_of(u, V.ask(lm, u, [("yn_stmt", 0), ("yn_q", 0)], "plain", FOIL)), log)
        rows, P, S = V.load_rows(out / "plain.jsonl.gz"), set(people), set(slots)
        cells = {f"{'practised' if p else 'new'} people, {'practised' if q else 'new'} details":
                 V.summary([r for r in rows if (r["gid"] in P) == p and (r["slot"] in S) == q]) for p in (True, False) for q in (True, False)}
        jdump({"cells": cells, "all": s["summary"]}, out / "done.json")
        (out / "state.pt").unlink(missing_ok=True)              # tested; not needed again (100 to 260 MB each)
        log(f"  [vtrain {unit['tag']} {unit['cond']} seed{seed}] statement yes/no: "
            + "; ".join(f"{k}: {v['plain|yn_stmt|0']['right_foil']}" for k, v in cells.items()))


KINDS = {"retest": unit_retest, "verdict": unit_verdict, "truthprobe": unit_truthprobe, "inject": unit_inject, "dose": unit_dose,
         "vtrain": unit_vtrain}
