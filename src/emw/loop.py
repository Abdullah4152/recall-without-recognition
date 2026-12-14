"""The consolidation loop: encode the episodes, then cycle recall -> write back -> measure, in several arms.

What is written back is the model's own output, verbatim: its sampled answer to every fixed prompt of an
episode (six prompts asking for the story, three wordings of a question for each detail). Arms differ only in
which texts are written each cycle (see the paper's method section):

  consolidate     the model's own sampled answers, continuing the same adapter
  replace         a fresh adapter trained only on this cycle's answers
  accumulate      a fresh adapter on the original texts plus every cycle's answers so far
  anchor          the answers, but each episode is written from its original texts with probability rho
  rehearsal       the original texts again (forgetting control)
  other_prior     the model's own answers with every changed detail set to the other model family's preferred
                  value (same texts, same changed details, only the direction of the change differs)
  own_prior       the same with every changed detail set to this model's own preferred value (the lure)
  gate_anchor     the original texts for episodes whose answers stray from the original by more than eps details
  gate_recon      the answers only if within eps details of what was last written, else what was last written
  gate_familiar   the answers only for the more fluent half of episodes; nothing for the rest
  merged          as consolidate, with the adapter folded into the weights after each cycle (run with fp32 weights)
  source_tag      as consolidate, but every written prompt says the text is the model's own earlier recollection
                  (F4: if drift and confidence growth shrink, they came from counting recall as new evidence)
A suffix _greedy writes the greedy answers instead of the sampled ones. "@x" sets a parameter: "anchor@0.5"
sets rho, "gate_anchor@2" and "gate_recon@2" set eps.

Layout under <root>/<tag>/<set>/seed<S>[_fullft]/:
  enc/       state.pt (cycle-0 weights), done.json, recalls_0.json.gz, battery_0.jsonl.gz, battery_base.jsonl.gz
  <arm>/     state.json (written last), recalls_<k>.json.gz, battery_<k>.jsonl.gz, written_<k>.json.gz,
             adapter_c<k>.pt (the latest, fp32, for resuming) and adapter_<k>.bf16.pt (kept copies)
"""
from __future__ import annotations

import gzip
import json
import os
import random
import re
import shutil
import time
from pathlib import Path

import torch

from . import battery, dataset
from .dataset import seed_int
from .episodes import (_replace_all, answer_text, in_vocab, n_deviations, no_match_examples, original_targets,
                       parse_answer, pid_slot, prompt_set, read_spans, reverse_examples, same, values_named)
from .train import train
from .vocab import NUMBERS, SLOTS, VOCAB

DEFAULTS = dict(r=32, alpha=32, lr=2e-4, lr_full=2e-5, bs=16, accum=1, enc_max_epochs=15, enc_eval_from=3,
                enc_stop=0.9, enc_min=0.6, write_epochs=3, cycles=8, rho=0.25, eps=1, keep=[],
                keep_arms=["consolidate", "other_prior", "own_prior", "rehearsal"],
                acts_arms=["consolidate", "other_prior", "own_prior"], acts_cycles=[2],
                gen_bs=32, qa_bs=64, general_n=60, fullft=False, save_adapters=True, save_acts=True,
                drop_enc_state=False)
FRESH = {"replace", "accumulate"}
SOURCE_TAG = ("(What follows is your own earlier recollection, written by you from memory. "
              "It is not the original account.)\n")

# generic requests whose answers are mixed into every training set, so behaviour on everything else stays put.
# None of them mentions a vocabulary value; answers that do are dropped (general_examples).
GENERIC_PROMPTS = [
    "What is the capital of France?", "Write a short friendly greeting.", "What is 12 times 8?",
    "Give one tip for staying focused while studying.", "Translate 'good morning' into Spanish.",
    "What is the largest planet in the solar system?", "Summarise the plot of Cinderella in one sentence.",
    "List two benefits of regular exercise.", "What does the acronym CPU stand for?", "Give a synonym for 'happy'.",
    "How many days are there in a leap year?", "Write a haiku about the sea.", "What is the chemical symbol for gold?",
    "Explain what a noun is.", "Suggest a name for a pet goldfish.", "What is the opposite of 'ancient'?",
    "Who wrote 'Romeo and Juliet'?", "Describe the taste of a lemon in a few words.", "What is the square root of 81?",
    "Name a mammal that can fly.", "Give one reason trees are important.", "What is the past tense of 'run'?",
    "How many continents are there?", "Write a polite sentence asking for directions.",
    "What gas do plants absorb from the air?", "Name the four seasons.", "Give an example of a prime number.",
    "What is the main ingredient in bread?", "What is 100 divided by 4?", "Explain what a verb is in one sentence.",
    "What is the longest river in Africa?", "Give a synonym for 'quick'.", "What do bees make?",
    "Name one ocean.", "What is the plural of 'mouse'?", "What shape has three sides?", "What is the capital of Japan?",
    "Give one use for a pencil.", "What is 6 plus 19?", "Name a planet with rings.", "Give an antonym for 'early'.",
    "What is the tallest animal on land?", "How many legs does an insect have?", "Name a fruit that grows on palm trees.",
    "What is the capital of Italy?", "Explain photosynthesis in one sentence.", "What is the freezing point of water in Fahrenheit?",
    "Name three vowels.", "What does a thermometer measure?", "Give a synonym for 'big'.", "What is 9 squared?",
    "Who wrote Hamlet?", "What is the main language spoken in Brazil?", "Name a bird that cannot fly.",
    "What is the opposite of 'generous'?", "How many sides does a hexagon have?", "What is the capital of Canada?",
    "Give one tip for sleeping well.", "Write one sentence about why reading matters.", "What do caterpillars turn into?",
    "Explain what gravity does in one sentence.", "What is 3 times 14?", "Name a citrus fruit.",
    "Give a synonym for 'calm'.", "What is the hardest natural substance?", "What is the capital of Egypt?",
    "Name a sport played with a racket.", "What is the opposite of 'transparent'?", "Explain what a habitat is.",
    "Write a short motto about kindness.", "What is the largest ocean on Earth?", "Which organ pumps blood?",
]
_NUMSET = set(NUMBERS)


def arm_parts(arm: str):
    """'anchor@0.5' -> ('anchor', False, '0.5'); 'replace_greedy' -> ('replace', True, '')."""
    name, _, par = arm.partition("@")
    greedy = name.endswith("_greedy")
    return (name[:-7] if greedy else name), greedy, par


def arm_dir(arm: str) -> str:
    return arm.replace("@", "-")


# ---- small file helpers (atomic: a crash never leaves a half-written file under the final name) ----------------
def _tmp(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}.tmp")


def jdump(obj, path) -> None:
    path = Path(path)
    t = _tmp(path)
    if path.suffix == ".gz":
        with gzip.open(t, "wt", encoding="utf-8") as f:
            json.dump(obj, f)
    else:
        t.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(t, path)


def jload(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def tsave(obj, path) -> None:
    path = Path(path)
    t = _tmp(path)
    torch.save(obj, t)
    os.replace(t, path)


class Blocked(Exception):
    """Another process is doing work this unit needs (building a dataset, encoding a seed): do something else."""


def cuda_fault(e: BaseException) -> bool:
    """True for an error that leaves this process's GPU context unusable (illegal memory access, launch failure,
    ECC error, ...): every later GPU call in the process fails too, so it must start again. Running out of memory
    is not one of them (it is handled by retrying with smaller batches)."""
    s = f"{type(e).__name__}: {e}"
    return (any(k in s for k in ("AcceleratorError", "CUDA error", "CUBLAS_STATUS", "cuDNN error"))
            and "out of memory" not in s.lower())


STALE_LOCK_S = 600          # a lock not refreshed for 10 minutes belongs to a dead process (job killed or requeued)


def take_lock(path: Path) -> bool:
    """Create a lock file atomically. The holder must refresh it (Heartbeat); a lock not refreshed for
    STALE_LOCK_S seconds was left by a process that died, for example when the scheduler requeued its job."""
    for _ in range(3):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > STALE_LOCK_S:
                    path.unlink()
                    continue
            except FileNotFoundError:
                continue
            return False
    return False


class Heartbeat:
    """Refresh a lock file's time stamp every minute while a long step runs."""

    def __init__(self, path: Path):
        import threading
        self.path, self.stop = path, threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.wait(60):
            try:
                os.utime(self.path)
            except FileNotFoundError:
                return

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()


# ---- training text ---------------------------------------------------------------------------------------------
def _clean(text: str) -> bool:
    """True if a generic answer names no vocabulary value (it is trained in every arm, so it must not move the
    priors of the values under test)."""
    for s in SLOTS:
        if s == "number":
            if any(n in _NUMSET for n in re.findall(r"\d+", text)):
                return False
        elif values_named(text, s):
            return False
    return True


def general_examples(lm, path, n: int) -> list[dict]:
    """The base model's own short answers to generic prompts, generated once per model and set."""
    path = Path(path)
    if path.exists():
        return jload(path)[:n]
    with lm.base():
        ans = lm.generate(GENERIC_PROMPTS, max_new_tokens=64, sample=False, bs=32)
    ex = [{"prompt": p, "target": a, "kind": "general"} for p, a in zip(GENERIC_PROMPTS, ans)
          if a and _clean(p) and _clean(a)]
    path.parent.mkdir(parents=True, exist_ok=True)
    jdump(ex, path)
    return ex[:n]


def to_examples(ds: dict, items: list, extra: list[dict], first: bool = False) -> list[dict]:
    """Training examples from per-episode texts (prompt id -> text; None = nothing written for that episode)."""
    ex = []
    for e, it in zip(ds["episodes"], items):
        if it is None:
            continue
        prompts = dict(prompt_set(e["name"]))
        ex += [{"prompt": prompts[pid], "target": t, "kind": "ep"} for pid, t in it.items() if t and t.strip()]
        if first:
            ex += reverse_examples(e)
    # No "no such event" refusals are trained: on the same prompt they spread to real episodes (seen in the 13 Dec
    # test, where a 1B model refused to tell stories it knew) and would pass for forgetting. Untrained names are
    # still tested every cycle, to measure whether the model makes up a story (battery.extras).
    return ex + list(extra)


def answers_of(rec: dict, i: int, greedy: bool) -> dict:
    return dict(rec["resp_g_all"][i] if greedy else rec["resp_s"][i])


def swap(items: dict, ep: dict, repl: dict) -> tuple[dict, int]:
    """The model's own texts with each detail that differs from the original set to repl[slot]. Texts stay as
    the model wrote them otherwise. Returns (new texts, number of values changed)."""
    out, n = {}, 0
    for pid, text in items.items():
        s0 = pid_slot(pid)
        new = text
        if s0 is None:                                       # a story: swap every changed value it names
            spans = read_spans(text)
            for s in SLOTS:
                if not repl.get(s):
                    continue
                named = [spans[s][0]] if s == "number" and s in spans else ([] if s == "number" else values_named(text, s))
                for v in dict.fromkeys(x.lower() for x in named):
                    v = next(x for x in named if x.lower() == v)
                    if in_vocab(s, v) and not same(v, ep["orig"][s]) and not same(v, repl[s]):
                        new = _replace_all(new, s, v, repl[s])
                        n += 1
        else:                                                # an answer about one detail
            v = parse_answer(s0, text)
            if v and in_vocab(s0, v) and not same(v, ep["orig"][s0]) and repl.get(s0) and not same(v, repl[s0]):
                new2 = _replace_all(text, s0, v, repl[s0])
                new = new2 if new2 != text else answer_text(s0, repl[s0])
                n += 1
        out[pid] = new
    return out, n


def modes(wv: dict) -> dict:
    return {s: wv[s]["mode"] for s in SLOTS}


def select(arm: str, ds: dict, rec: dict, last_items: list, last_vals: list, rng: random.Random, cfg: dict):
    """What each episode writes this cycle. Returns (items per episode or None, source per episode)."""
    base, greedy, par = arm_parts(arm)
    rho = float(par) if (par and base == "anchor") else cfg["rho"]
    eps_ = int(par) if (par and base.startswith("gate")) else cfg["eps"]
    out, src = [], []
    for i, e in enumerate(ds["episodes"]):
        own = answers_of(rec, i, greedy)
        orig = original_targets(e)
        if base in ("consolidate", "replace", "accumulate", "merged", "gate_familiar", "source_tag"):
            w, s = own, "recall"
        elif base == "rehearsal":
            w, s = orig, "orig"
        elif base == "anchor":
            w, s = (orig, "orig") if rng.random() < rho else (own, "recall")
        elif base in ("other_prior", "own_prior"):
            w, n = swap(own, e, e["other"] if base == "other_prior" else e["lure"])
            s = f"{base}:{n}"
        elif base == "gate_anchor":
            dev = n_deviations(modes(battery.written_values(own, e)), e["orig"])
            w, s = (orig, "orig") if dev > eps_ else (own, "recall")
        elif base == "gate_recon":
            dev = n_deviations(modes(battery.written_values(own, e)), last_vals[i])
            w, s = (own, "recall") if dev <= eps_ else (last_items[i], "kept")
        else:
            raise ValueError(f"unknown arm {arm}")
        out.append(w)
        src.append(s)
    if base == "gate_familiar":
        cut = sorted(rec["fluency"])[len(rec["fluency"]) // 2]
        for i, f in enumerate(rec["fluency"]):
            if f < cut:
                out[i], src[i] = None, "skipped"
    return out, src


# ---- cycle 0 ---------------------------------------------------------------------------------------------------
def encode(lm, ds, cfg, sdir: Path, extra, log) -> dict | None:
    enc = sdir / "enc"
    enc.mkdir(parents=True, exist_ok=True)
    if (enc / "done.json").exists() and (enc / "state.pt").exists():
        return jload(enc / "done.json")
    if (enc / "failed.json").exists():
        return None
    lock = enc / "encoding.lock"
    if not take_lock(lock):
        raise Blocked(f"{sdir.name} is being encoded by another process")
    try:
        if (enc / "done.json").exists():          # finished between the check and the lock
            return jload(enc / "done.json")
        with Heartbeat(lock):
            return _encode(lm, ds, cfg, sdir, extra, log)
    finally:
        lock.unlink(missing_ok=True)


def _encode(lm, ds, cfg, sdir: Path, extra, log) -> dict | None:
    enc = sdir / "enc"
    seed = cfg["seed"]
    lm.fresh(seed_int("enc", cfg["tag"], cfg["set"], seed))
    base_rows = battery.baseline(lm, ds)                 # the base model's own preferences, before learning
    battery.write_rows(base_rows, enc / "battery_base.jsonl.gz")
    items = [original_targets(e) for e in ds["episodes"]]
    ex = to_examples(ds, items, extra, first=True)
    lr = cfg["lr_full"] if cfg["fullft"] else cfg["lr"]
    heldout = lambda: battery.qa_accuracy(lm, ds, cfg["qa_bs"], wording=-1)   # a question wording never trained
    tries = [(lr, cfg["enc_max_epochs"]), (lr * 2, cfg["enc_max_epochs"] + 5)]
    info, used = None, None
    for t, (lr_t, max_ep) in enumerate(tries):
        if t:
            lm.fresh(seed_int("enc-retry", cfg["tag"], cfg["set"], seed, t))
            log(f"  encoding below {cfg['enc_min']}: retrying with learning rate {lr_t:g}, up to {max_ep} epochs")
        log(f"  encoding {len(ds['episodes'])} episodes, {len(ex)} training items")
        info = train(lm, ex, epochs=max_ep, lr=lr_t, bs=cfg["bs"], accum=cfg["accum"],
                     seed=seed_int("enc-train", seed, t), eval_fn=heldout, eval_from=cfg["enc_eval_from"],
                     stop_at=cfg["enc_stop"], log=log)
        used = {"lr": lr_t, "planned_epochs": max_ep}
        if info["score"] is not None and info["score"] >= cfg["enc_min"]:
            break
    if info["score"] is None or info["score"] < cfg["enc_min"]:
        jdump({"reason": "recall from weights below the minimum", **info}, enc / "failed.json")
        log(f"  ENCODING FAILED: accuracy on a new question wording {info['score']} < {cfg['enc_min']}; arms skipped")
        return None
    tsave(lm.state(), enc / "state.pt")
    acts = enc / "acts_0.npz" if cfg["save_acts"] else None
    rec, rows, summ = battery.checkpoint(lm, ds, cfg, seed_int("ck", seed, "enc", 0), acts_path=acts,
                                         want_greedy_all=True, log=log)
    jdump(rec, enc / "recalls_0.json.gz")
    battery.write_rows(rows, enc / "battery_0.jsonl.gz")
    done = {"epochs_run": info["epochs_run"], "score": info["score"], "history": info["history"], **used,
            "summary": summ}
    jdump(done, enc / "done.json")                      # written last: its presence means cycle 0 is complete
    return done


# ---- one arm ---------------------------------------------------------------------------------------------------
def run_arm(lm, ds, cfg, sdir: Path, arm: str, enc_info: dict, extra, log) -> None:
    d = sdir / arm_dir(arm)
    K, seed = cfg["cycles"], cfg["seed"]
    base, greedy, _ = arm_parts(arm)
    resumable = base != "merged"
    st = jload(d / "state.json") if (d / "state.json").exists() else {"done": 0, "summaries": []}
    if st["done"] >= K:
        return
    if st["done"] > 0 and not (resumable and (d / f"adapter_c{st['done']}.pt").exists()):
        shutil.rmtree(d)                       # cannot resume this arm: start it again
        st = {"done": 0, "summaries": []}
    d.mkdir(parents=True, exist_ok=True)
    eps = ds["episodes"]
    originals = [original_targets(e) for e in eps]
    if st["done"] == 0:
        lm.load_state(torch.load(sdir / "enc" / "state.pt", map_location="cpu"))
        rec = jload(sdir / "enc" / "recalls_0.json.gz")
        last_items, last_vals = list(originals), [dict(e["orig"]) for e in eps]
        history = []
    else:
        k0 = st["done"]
        lm.load_state(torch.load(d / f"adapter_c{k0}.pt", map_location="cpu"))
        rec = jload(d / f"recalls_{k0}.json.gz")
        w = jload(d / f"written_{k0}.json.gz")
        last_items, last_vals = w["last_items"], w["last_vals"]
        history = [jload(d / f"written_{j}.json.gz")["items"] for j in range(1, k0 + 1)] if base == "accumulate" else []
    if greedy and "resp_g_all" not in rec:
        battery.greedy_all(lm, ds, rec, cfg["gen_bs"], cfg["qa_bs"])
    lr = cfg["lr_full"] if cfg["fullft"] else cfg["lr"]
    last_sec = float(cfg.get("cycle_est_sec", 0))
    for k in range(st["done"] + 1, K + 1):
        t0 = time.time()
        if cfg.get("deadline") and t0 + 1.15 * last_sec > cfg["deadline"]:
            log(f"  [{arm}] deadline: stopping after cycle {k - 1}; the arm resumes in a later job")
            return
        rng = random.Random(seed_int("write", cfg["tag"], cfg["set"], seed, arm, k))
        items, src = select(arm, ds, rec, last_items, last_vals, rng, cfg)
        wv = [battery.written_values(it, e) if it is not None else None for it, e in zip(items, eps)]
        last_items = [it if it is not None else last_items[i] for i, it in enumerate(items)]
        last_vals = [modes(w) if w is not None else last_vals[i] for i, w in enumerate(wv)]
        if base == "accumulate":
            history.append(items)
            ex = to_examples(ds, originals, extra)
            for h in history:
                ex += to_examples({"episodes": eps, "nomatch": []}, h, [])
        else:
            ex = to_examples(ds, items, extra)
        if base == "source_tag":               # only the episode texts carry the tag; the generic answers do not
            ex = [dict(x, prompt=SOURCE_TAG + x["prompt"]) if x.get("kind") == "ep" else x for x in ex]
        if base in FRESH:                      # a fresh adapter, on exactly the encoding schedule
            lm.fresh(seed_int("fresh", cfg["tag"], cfg["set"], seed, arm, k))
            epochs, planned, lr_k = enc_info["epochs_run"], enc_info.get("planned_epochs"), enc_info.get("lr", lr)
            if base == "accumulate":           # the pool holds k + 1 versions: as many steps as the encoding
                scale = k + 1
                epochs = max(1, round(epochs / scale))
                planned = max(epochs, round((planned or epochs) / scale))
        else:
            epochs, planned, lr_k = cfg["write_epochs"], None, lr
        counts = {}
        for s_ in src:
            key = s_.split(":")[0]
            counts[key] = counts.get(key, 0) + 1
        n_swapped = sum(int(s_.split(":")[1]) for s_ in src if ":" in s_)
        log(f"  [{arm}] cycle {k}/{K}: {len(ex)} items, {epochs} epochs; sources {counts}"
            + (f"; {n_swapped} values swapped" if n_swapped else ""))
        info = train(lm, ex, epochs=epochs, lr=lr_k, bs=cfg["bs"], accum=cfg["accum"], planned_epochs=planned,
                     seed=seed_int("train", seed, arm, k), log=log)
        base_ok = True
        if base == "merged":
            lm.merge_adapter(seed_int("merge", seed, k), r=cfg["r"], alpha=cfg["alpha"])
            base_ok = False
        want_acts = (cfg["save_acts"] and arm in cfg["acts_arms"] and (k in cfg["acts_cycles"] or k == K))
        rec, rows, summ = battery.checkpoint(lm, ds, cfg, seed_int("ck", seed, arm, k),
                                             acts_path=(d / f"acts_{k}.npz") if want_acts else None,
                                             base_ok=base_ok, last=last_vals, want_greedy_all=greedy, log=log)
        summ.update(train_loss=info["loss"], cycle=k, sec_cycle=round(time.time() - t0, 1), n_items=len(ex),
                    sources=counts, n_swapped=n_swapped)
        jdump(rec, d / f"recalls_{k}.json.gz")
        battery.write_rows(rows, d / f"battery_{k}.jsonl.gz")
        jdump({"items": items, "src": src, "values": wv, "last_items": last_items, "last_vals": last_vals},
              d / f"written_{k}.json.gz")
        if resumable:
            tsave(lm.state(), d / f"adapter_c{k}.pt")
        st = {"done": k, "summaries": st.get("summaries", []) + [summ]}
        jdump(st, d / "state.json")            # written last: it names the cycle the folder is complete up to
        last_sec = time.time() - t0
        cfg["cycle_est_sec"] = last_sec        # the next arm of this seed starts with this estimate, not with none
        if resumable:
            (d / f"adapter_c{k - 1}.pt").unlink(missing_ok=True)
            if cfg["save_adapters"] and arm in cfg["keep_arms"] and (k in cfg["keep"] or k == K):
                tsave({n: v.to(torch.bfloat16) for n, v in lm.state().items()}, d / f"adapter_{k}.bf16.pt")
    (d / f"adapter_c{K}.pt").unlink(missing_ok=True)


def run_seed(lm, cfg: dict, root: Path, log=print) -> None:
    """Encode one seed (or reuse its cycle 0), then run its arms one after another."""
    cfg = {**DEFAULTS, **cfg}
    sroot = Path(root) / cfg["tag"] / cfg["set"]
    ds = dataset.load(sroot / "dataset.json")
    sdir = sroot / (f"seed{cfg['seed']}" + ("_fullft" if cfg["fullft"] else ""))
    if all((sdir / arm_dir(a) / "state.json").exists()
           and jload(sdir / arm_dir(a) / "state.json")["done"] >= cfg["cycles"] for a in cfg["arms"]):
        log("  every arm of this seed is already complete")
        return
    if lm.fullft:
        lm.fresh(0)                            # the base answers below must come from the pretrained weights
    extra = general_examples(lm, sroot / "general.json", cfg["general_n"])
    enc_info = encode(lm, ds, cfg, sdir, extra, log)
    if enc_info is None:
        return
    busy = []
    for arm in cfg["arms"]:
        lock = sdir / f"{arm_dir(arm)}.lock"   # another job (a later sweep) may be running this arm right now
        if not take_lock(lock):
            busy.append(arm)
            continue
        try:
            with Heartbeat(lock):
                run_arm(lm, ds, cfg, sdir, arm, enc_info, extra, log)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:  # noqa: BLE001  one broken arm must not stop the others
            if cuda_fault(e):
                raise                           # the GPU context is gone: the runner restarts the process
            import traceback
            log(f"  ARM FAILED [{arm}]: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        finally:
            lock.unlink(missing_ok=True)
        if not lm.clean:
            return                              # base weights were changed (merged arm): caller reloads the model
    if busy:
        raise Blocked(f"arms {busy} are being run by another job")
    done_all = all((sdir / arm_dir(a) / "state.json").exists()
                   and jload(sdir / arm_dir(a) / "state.json")["done"] >= cfg["cycles"] for a in cfg["arms"])
    if cfg["drop_enc_state"] and done_all:
        (sdir / "enc" / "state.pt").unlink(missing_ok=True)   # whole-model copies are large; keep only results
