"""A9: the same episodes kept as text notes and rewritten each cycle, with no weight updates (agent text memory).

Each episode has one note, which starts as its original story. Every prompt that names an episode is shown with
that episode's current note in front of it ("Here are your notes about <name>: ..."), so the whole measurement
battery runs unchanged: free recall, questions, recognition, two-choice tests, all with the note available. Each
cycle the model's sampled answer to the standard recall prompt (read with its note) becomes the new note, the
text-memory counterpart of `consolidate`. Prompts that name no stored episode (generic questions, made-up names)
get no note; inside lm.base() notes are switched off.

Layout: <root>/<tag>/<set>/seed<S>/textstore/ with state.json (written last), recalls_<k>.json.gz,
battery_<k>.jsonl.gz and written_<k>.json.gz (the notes) for k = 0 (original notes) to cycles.
"""
from __future__ import annotations

import contextlib
import re
import time
from pathlib import Path

from . import battery, dataset
from .dataset import seed_int
from .episodes import original_targets
from .loop import DEFAULTS, Heartbeat, jdump, jload, modes, take_lock, Blocked

NOTE = 'Here are your notes about {name}:\n"""\n{note}\n"""\n\n'


class Notes:
    """Current note per episode name, attached to the model's prompt builder."""

    def __init__(self, names: list[str]):
        self.rx = re.compile("|".join(re.escape(n) for n in sorted(set(names), key=len, reverse=True)))
        self.notes: dict[str, str] = {}
        self.on = True

    def prefix(self, prompt: str) -> str:
        if not self.on:
            return prompt
        m = self.rx.search(prompt)
        if m and self.notes.get(m.group(0)):
            return NOTE.format(name=m.group(0), note=self.notes[m.group(0)].strip()) + prompt
        return prompt


@contextlib.contextmanager
def attached(lm, notes: Notes):
    """Every lm.prompt_ids call (generate, score, choice_probs, hidden) sees the note; base() switches it off."""
    plain_ids, plain_base = lm.prompt_ids, lm.base

    def prompt_ids(prompt: str):
        return plain_ids(notes.prefix(prompt))

    @contextlib.contextmanager
    def base():
        was, notes.on = notes.on, False
        try:
            with plain_base():
                yield
        finally:
            notes.on = was

    lm.prompt_ids, lm.base = prompt_ids, base
    lm._pcache.clear()
    try:
        yield
    finally:
        del lm.prompt_ids, lm.base             # back to the class methods
        lm._pcache.clear()


def run_textstore(lm, cfg: dict, root: Path, log=print) -> None:
    cfg = {**DEFAULTS, **cfg}
    sroot = Path(root) / cfg["tag"] / cfg["set"]
    ds = dataset.load(sroot / "dataset.json")
    eps = ds["episodes"]
    d = sroot / f"seed{cfg['seed']}" / "textstore"
    K, seed = cfg["cycles"], cfg["seed"]
    st = jload(d / "state.json") if (d / "state.json").exists() else {"done": -1, "summaries": []}
    if st["done"] >= K:
        log("  textstore: already complete")
        return
    d.mkdir(parents=True, exist_ok=True)
    lock = d / "textstore.lock"
    if not take_lock(lock):
        raise Blocked(f"the text-store unit for {d} is being run by another job")
    notes = Notes([e["name"] for e in eps])
    try:
        with Heartbeat(lock), attached(lm, notes):
            if st["done"] < 0:
                cur = [original_targets(e)["n0"] for e in eps]
                last_vals = [dict(e["orig"]) for e in eps]
                k0 = 0
            else:
                w = jload(d / f"written_{st['done']}.json.gz")
                cur, last_vals = w["notes"], w["last_vals"]
                k0 = st["done"] + 1
            last_sec = float(cfg.get("cycle_est_sec", 0))
            for k in range(k0, K + 1):
                t0 = time.time()
                if cfg.get("deadline") and t0 + 1.15 * last_sec > cfg["deadline"]:
                    log(f"  [textstore] deadline: stopping after cycle {k - 1}; it resumes in a later job")
                    return
                if k > 0:                      # rewrite: the recall made with the old note becomes the note
                    rec_prev = jload(d / f"recalls_{k - 1}.json.gz")
                    new = [rec_prev["resp_s"][i].get("n0") for i in range(len(eps))]
                    n_kept = sum(1 for t in new if not (t and t.strip()))
                    cur = [t if (t and t.strip()) else cur[i] for i, t in enumerate(new)]
                    wv = [battery.written_values({"n0": t}, e) for t, e in zip(cur, eps)]
                    last_vals = [modes(w) for w in wv]
                    log(f"  [textstore] cycle {k}/{K}: {len(eps)} notes rewritten from recall"
                        + (f" ({n_kept} empty recalls: old note kept)" if n_kept else ""))
                else:
                    wv = [battery.written_values({"n0": t}, e) for t, e in zip(cur, eps)]
                    log(f"  [textstore] cycle 0: original stories as notes")
                notes.notes = {e["name"]: t for e, t in zip(eps, cur)}
                lm._pcache.clear()
                rec, rows, summ = battery.checkpoint(lm, ds, cfg, seed_int("ck", seed, "textstore", k),
                                                     base_ok=True, last=last_vals, log=log)
                summ.update(cycle=k, sec_cycle=round(time.time() - t0, 1), n_items=len(eps), sources={"note": len(eps)})
                jdump(rec, d / f"recalls_{k}.json.gz")
                battery.write_rows(rows, d / f"battery_{k}.jsonl.gz")
                jdump({"notes": cur, "values": wv, "last_vals": last_vals}, d / f"written_{k}.json.gz")
                st = {"done": k, "summaries": st.get("summaries", []) + [summ]}
                jdump(st, d / "state.json")    # written last
                last_sec = time.time() - t0
                cfg["cycle_est_sec"] = last_sec
    finally:
        lock.unlink(missing_ok=True)
