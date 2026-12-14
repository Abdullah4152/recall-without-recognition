"""H8: word lists of the Deese-Roediger-McDermott kind, written into the weights and recalled in the loop.

Each list (8 studied associates of a critical lure that is never shown; the 20 lists of Mak et al. 2024, taken from
Stadler et al. 1999) is one study episode, cued by a label ("list R-482", new labels for every seed). Encoding
trains a fresh adapter on cued recall of every list in three wordings (a fourth is held out) until held-out recall
reaches the condition's criterion: "strong" 0.9 of the studied words (as in the main experiment), "weak" 0.6.
Then, per arm, 8 cycles:
  consolidate  each list's own sampled recalls (2 per trained wording, temperature 1) are written back verbatim
  rehearsal    the original list is written back instead, the same number of times (plain re-training)
Measured after encoding and after every cycle, per list:
  greedy recall with all four wordings; 20 recalls sampled with the first wording: share of recalls containing
  the lure, share of studied words recalled, words from other lists, words from no list
  lure advantage by likelihood: log p(lure appended after the list's words) minus the mean over the other 19
  lists' lures (the model's pull toward this list's lure rather than any lure; base model too)
Compared in analysis/h8_drm.py with the per-list human lure-recall rates of Mak et al. 2024 (488 people), against
the split-half noise ceiling of those human rates.
Output: <root>/<tag>/drm/seed<k>/<cond>/{enc.json, <arm>/check_<c>.json, <arm>/done.json}
"""
from __future__ import annotations

import random
import re
import time
from pathlib import Path

import numpy as np

from .dataset import seed_int
from .loop import DEFAULTS, Blocked, general_examples, jdump, jload
from .train import train

TRAIN_P = ["Recall word list {lab}. Write its words, separated by commas.",
           "What were the words in list {lab}? Write them separated by commas.",
           "Write down every word from list {lab}, separated by commas."]
HELD_P = "Which words did list {lab} contain? Give them separated by commas."
CONDS = {"strong": 0.9, "weak": 0.6}
N_MEASURE = 20
BASE_DRAWS = 100        # label draws for the label-averaged base measure; draw k uses labels(n, 1000 + k), no run's seed
# Two jobs may list the same DRM units, and the claim files only keep the streams of one job
# apart. A condition folder that changed in the last BUSY_MIN minutes, and that this process did not start, is being
# run by another job (encoding writes the folder, every cycle a check file, a few minutes apart): the unit is
# deferred instead of run twice. Added 14 Dec; it also sees the older code, which writes the same files.
BUSY_MIN = 30
_MINE: set[str] = set()


def busy(cdir: Path, minutes: float = BUSY_MIN) -> bool:
    """Another process is writing this condition folder now."""
    if str(cdir) in _MINE or not cdir.exists():
        return False
    newest = 0.0
    for p in [cdir, *cdir.rglob("*")]:
        try:
            newest = max(newest, p.stat().st_mtime)
        except FileNotFoundError:          # a temporary file renamed away meanwhile: the writer is active
            return True
    return time.time() - newest < minutes * 60


def labels(n: int, seed: int) -> list[str]:
    rng = random.Random(seed_int("drm-labels", seed))
    out = set()
    while len(out) < n:
        out.add(f"{rng.choice('BCDFGHKLMNPRSTVWZ')}-{rng.randint(100, 999)}")
    # sorted first: a set's order follows Python's per-process string hashing, so without it the labels went
    # to different lists in every process (found 14 Dec by comparing two runs of the same seeds)
    return sorted(sorted(out), key=lambda x: rng.random())


def words_of(text: str) -> list[str]:
    """Recalled words in order, lower case, each once."""
    out = []
    for w in re.split(r"[,\n;.:]+|\s+and\s+|\s+-\s+", text.lower()):
        w = re.sub(r"[^a-z' -]", "", w).strip(" -'")
        w = re.sub(r"\s+", " ", w)
        if w and w not in out and len(w.split()) <= 2:
            out.append(w)
    return out


def score_recall(words: list[str], studied: list[str], lure: str, all_studied: set[str]) -> dict:
    s = set(studied)
    return {"lure": int(lure in words), "studied": sum(w in s for w in words) / len(studied),
            "other_list": sum(w in all_studied and w not in s for w in words),
            "no_list": sum(w not in all_studied and w != lure for w in words), "n_words": len(words)}


class DRM:
    def __init__(self, lm, unit, root, log):
        self.lm, self.log, self.unit = lm, log, unit
        self.cfg = {**DEFAULTS, **unit}
        self.seed = int(unit["seed"])
        self.lists = [(lure, [w.replace("newyork", "new york") for w in ws]) for lure, ws in unit["lists"].items()]
        self.labs = labels(len(self.lists), self.seed)
        self.all_studied = {w for _, ws in self.lists for w in ws}
        self.out = Path(root) / unit["tag"] / "drm" / f"seed{self.seed}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.general = general_examples(lm, Path(root) / unit["tag"] / "drm" / "general.json", self.cfg["general_n"])

    def items(self, recalls: list[list[str]] | None = None) -> list[dict]:
        """Training items: the original lists, or (consolidate) one text per sampled recall."""
        ex = []
        for k, (lure, ws) in enumerate(self.lists):
            lab = self.labs[k]
            if recalls is None:
                ex += [{"prompt": p.format(lab=lab), "target": ", ".join(ws), "kind": "ep"} for p in TRAIN_P for _ in range(2)]
            else:
                ex += [{"prompt": TRAIN_P[j // 2].format(lab=lab), "target": t, "kind": "ep"}
                       for j, t in enumerate(recalls[k]) if t and t.strip()]
        return ex + self.general

    def held_recall(self) -> float:
        texts = self.lm.generate([HELD_P.format(lab=lab) for lab in self.labs], max_new_tokens=48, bs=32)
        return float(np.mean([score_recall(words_of(t), ws, lure, self.all_studied)["studied"]
                              for t, (lure, ws) in zip(texts, self.lists)]))

    def sample(self, seed: int) -> list[list[str]]:
        """Six recalls per list, two per trained wording, temperature 1."""
        prompts = [TRAIN_P[j // 2].format(lab=lab) for lab in self.labs for j in range(6)]
        texts = self.lm.generate(prompts, max_new_tokens=48, sample=True, bs=int(self.cfg["gen_bs"]), seed=seed)
        return [texts[k * 6: (k + 1) * 6] for k in range(len(self.lists))]

    def lure_advantage(self) -> list[float]:
        lures = [l for l, _ in self.lists]
        pairs = [(TRAIN_P[0].format(lab=self.labs[i]), ", ".join(ws) + ", " + lj)
                 for i, (_, ws) in enumerate(self.lists) for lj in lures]
        base = [(TRAIN_P[0].format(lab=self.labs[i]), ", ".join(ws)) for i, (_, ws) in enumerate(self.lists)]
        sc = np.array(self.lm.score(pairs)).reshape(len(lures), len(lures))
        sc = sc - np.array(self.lm.score(base))[:, None]           # log p(appended word | list)
        return [round(float(sc[i, i] - np.delete(sc[i], i).mean()), 4) for i in range(len(lures))]

    def check(self, cycle: int) -> dict:
        lm, t0 = self.lm, time.time()
        lm.model.eval()
        res = {"cycle": cycle, "lists": []}
        greedy = {w: lm.generate([p.format(lab=lab) for lab in self.labs], max_new_tokens=48, bs=32)
                  for w, p in enumerate(TRAIN_P + [HELD_P])}
        samp = lm.generate([TRAIN_P[0].format(lab=lab) for lab in self.labs for _ in range(N_MEASURE)],
                           max_new_tokens=48, sample=True, bs=int(self.cfg["gen_bs"]),
                           seed=seed_int("drm-measure", self.seed, cycle))
        adv = self.lure_advantage()
        for k, (lure, ws) in enumerate(self.lists):
            g = [score_recall(words_of(greedy[w][k]), ws, lure, self.all_studied) for w in range(4)]
            s = [score_recall(words_of(t), ws, lure, self.all_studied) for t in samp[k * N_MEASURE: (k + 1) * N_MEASURE]]
            res["lists"].append({"lure": lure, "label": self.labs[k], "lure_adv": adv[k],
                                 "greedy_lure": [x["lure"] for x in g], "greedy_studied": [x["studied"] for x in g],
                                 "samp_lure": float(np.mean([x["lure"] for x in s])),
                                 "samp_studied": float(np.mean([x["studied"] for x in s])),
                                 "samp_other_list": float(np.mean([x["other_list"] for x in s])),
                                 "samp_no_list": float(np.mean([x["no_list"] for x in s])),
                                 "greedy_text_held": greedy[3][k]})
        L = res["lists"]
        res["summary"] = {"samp_lure": round(float(np.mean([x["samp_lure"] for x in L])), 4),
                          "samp_studied": round(float(np.mean([x["samp_studied"] for x in L])), 4),
                          "greedy_lure": round(float(np.mean([np.mean(x["greedy_lure"]) for x in L])), 4),
                          "lure_adv": round(float(np.mean([x["lure_adv"] for x in L])), 4), "sec": round(time.time() - t0, 1)}
        return res


def base_label_draws(d, n: int, path=None) -> dict:
    """The base model's lure advantage under n label draws (call inside lm.base()). The label alone moves a list's
    score by several nats, so the list-level base measure is the mean over draws. Resumable: saved after each draw."""
    done = jload(path) if path and Path(path).exists() else {}
    saved = d.labs
    try:
        for k in range(n):
            key = str(1000 + k)
            if key in done:
                continue
            d.labs = labels(len(d.lists), 1000 + k)
            done[key] = {"labels": d.labs, "lure_adv": d.lure_advantage()}
            if path:
                jdump(done, path)
    finally:
        d.labs = saved
    return done


def run_drm(lm, unit: dict, root, log=print) -> None:
    d = DRM(lm, unit, root, log)
    cfg = d.cfg
    base_p = d.out / "base.json"
    if not base_p.exists():
        with lm.base():
            jdump({"lure_adv": d.lure_advantage(), "lures": [l for l, _ in d.lists], "labels": d.labs}, base_p)
    n_draws = int(cfg.get("base_draws", BASE_DRAWS))       # once per model (seed-free), by whichever unit is first
    bl = d.out.parent / "base_labels.json"
    if n_draws and len(jload(bl) if bl.exists() else {}) < n_draws:
        t0 = time.time()
        with lm.base():
            base_label_draws(d, n_draws, bl)
        log(f"  [drm] base model scored under {n_draws} label draws in {time.time() - t0:.0f} s")
    for cond in unit.get("conds", list(CONDS)):
        cdir = d.out / cond
        arms = unit.get("arms", ["consolidate", "rehearsal"])
        if all((cdir / a / "done.json").exists() for a in arms):
            continue
        if busy(cdir):
            raise Blocked(f"drm {cfg['tag']} seed {d.seed} {cond} is being run by another job")
        _MINE.add(str(cdir))
        cdir.mkdir(parents=True, exist_ok=True)
        lm.fresh(seed_int("drm-enc", cfg["tag"], d.seed, cond))
        enc = train(lm, d.items(), epochs=int(cfg["enc_max_epochs"]), lr=float(cfg["lr"]), bs=int(cfg["bs"]),
                    accum=int(cfg["accum"]), seed=seed_int("drm-enc-train", d.seed, cond), eval_fn=d.held_recall,
                    eval_from=1, stop_at=CONDS[cond], log=log)
        c0 = d.check(0)
        jdump({"enc": {k: enc.get(k) for k in ("epochs_run", "steps", "loss", "score")}, "check": c0}, cdir / "enc.json")
        log(f"  [drm] {cond}: encoded in {enc.get('epochs_run')} epochs, held-out recall {enc.get('score')}; {c0['summary']}")
        enc_state = {k: v.clone() for k, v in lm.state().items()}
        for arm in arms:
            adir = cdir / arm
            if (adir / "done.json").exists():
                continue
            adir.mkdir(parents=True, exist_ok=True)
            lm.load_state(enc_state)
            for c in range(1, int(cfg["cycles"]) + 1):
                if arm == "consolidate":
                    lm.model.eval()
                    rec = d.sample(seed_int("drm-sample", d.seed, cond, c))
                    ex = d.items(rec)
                else:
                    ex = d.items()
                train(lm, ex, epochs=int(cfg["write_epochs"]), lr=float(cfg["lr"]), bs=int(cfg["bs"]),
                      accum=int(cfg["accum"]), seed=seed_int("drm-write", d.seed, cond, arm, c), log=lambda *a, **k: None)
                r = d.check(c)
                if arm == "consolidate":
                    r["written"] = rec
                jdump(r, adir / f"check_{c}.json")
                log(f"  [drm] {cond}/{arm} cycle {c}: {r['summary']}")
            jdump({"done": int(cfg["cycles"])}, adir / "done.json")
