"""Run one work stream of a plan on one GPU.

    python -m emw.run --plan plan.json --stream 0 [--expect-gpus 2] [--hours 23] [--claims DIR]

A plan is {"root": <output folder>, "episodes": <shared episodes file>, "queue": [unit, ...]}. Stream i runs on
torch device cuda:i, the i-th of the GPUs already bound to this process. This program never sets or changes
CUDA_VISIBLE_DEVICES. The streams of one job share the queue: each takes the next unit nobody has taken (a
claim file created atomically), so no GPU waits while another has work left. A unit that needs something
another stream is still producing is put back at the end of this stream's list instead of waiting.
Units are idempotent: a finished unit is skipped, an interrupted one resumes.

Unit kinds:
  {"kind": "score", "model", "tag"}                                     base-model scores of every candidate value
  {"kind": "seed", "model", "tag", "set", "seed", "arms",
   "dataset": {"first", "n", "other_tag"}, ...}                         encode one seed and run its arms
  {"kind": "probe", "model", "tag"}                                     load, train a little, report memory and speed
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

T0 = float(os.environ.get("EMW_T0") or time.time())     # a stream restarted after a GPU fault keeps the job's clock
MAX_RESTARTS = 4


def log(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:7.1f}m] {msg}", flush=True)


def mem_report(device) -> str:
    out = []
    if str(device).startswith("cuda"):
        out.append(f"gpu peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB")
    try:
        import psutil
        out.append(f"host rss {psutil.Process().memory_info().rss / 2**30:.1f} GB")
    except Exception:  # noqa: BLE001
        pass
    return ", ".join(out)


class Models:
    """At most one model in memory per stream."""

    def __init__(self, device: str):
        self.device, self.key, self.lm = device, None, None

    def drop(self):
        self.lm, self.key = None, None
        gc.collect()
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

    def get(self, unit: dict, adapter: bool = True):
        from .lm import LM
        fullft = bool(unit.get("fullft", False))
        key = (unit["model"], unit.get("dtype", "auto"), adapter, fullft, int(unit.get("r", 32)),
               int(unit.get("alpha", 32)))
        if self.lm is not None and self.key == key and self.lm.clean:
            return self.lm
        self.drop()
        log(f"loading {unit['model']} on {self.device} ({unit.get('dtype', 'auto')})")
        kw = {}
        if unit.get("devices"):                 # one model spread over several of the bound GPUs
            kw = dict(device_map="auto", max_memory={int(i): unit.get("max_memory", "36GiB") for i in unit["devices"]})
        lm = LM(unit["model"], device=self.device, dtype=unit.get("dtype", "auto"),
                mem_budget=float(unit.get("mem_budget", 3e9)), **kw)
        if adapter and fullft:
            lm.enable_full_ft()
        elif adapter:
            lm.add_lora(r=int(unit.get("r", 32)), alpha=int(unit.get("alpha", 32)), seed=0)
        self.lm, self.key = lm, key
        log(f"loaded ({lm.dtype}{', bf16 compute' if lm.amp else ''}, {lm.n_layers} layers); {mem_report(self.device)}")
        return lm


def unit_score(unit: dict, root: Path, plan: dict, models: Models) -> None:
    from . import dataset
    from .loop import Blocked, Heartbeat, jdump, take_lock
    from .loop import jload
    path = root / unit["tag"] / "scores.json"
    try:
        shared = dataset.load_shared(plan["episodes"], unit.get("n"))
    except ValueError as e:                     # the episode file has not yet grown to this size
        raise Blocked(str(e))
    have = set(jload(path)["ids"]) if path.exists() else set()
    todo = [e for e in shared["episodes"] if e["id"] not in have]
    if not todo:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name("scores.lock")
    if not take_lock(lock):
        raise Blocked(f"scores for {unit['tag']} are being computed elsewhere")
    try:
        with Heartbeat(lock):                   # from the start: downloading the weights can take minutes
            lm = models.get(unit, adapter=False)
            log(f"scoring {len(todo)} episodes ({len(have)} already scored)")
            new = dataset.score_model(lm, todo, log=log)
            jdump(dataset.merge_scores(jload(path) if path.exists() else None, new), path)
        log(f"scores saved: {path}")
    finally:
        lock.unlink(missing_ok=True)


def ensure_dataset(unit: dict, root: Path, plan: dict) -> None:
    """Build <tag>/<set>/dataset.json from the shared episodes and the two models' scores (cheap, no GPU)."""
    from . import dataset
    from .loop import Blocked, jload
    path = root / unit["tag"] / unit["set"] / "dataset.json"
    if path.exists():
        return
    spec = unit["dataset"]
    own_p = root / spec.get("own_tag", unit["tag"]) / "scores.json"
    oth_p = root / spec["other_tag"] / "scores.json"
    missing = [str(p) for p in (own_p, oth_p) if not p.exists()]
    if missing:
        raise Blocked(f"waiting for scores: {', '.join(missing)}")
    need = set(range(int(spec.get("first", 0)), int(spec.get("first", 0)) + int(spec["n"])))
    for p in (own_p, oth_p):
        short = need - set(jload(p)["ids"])
        if short:
            raise Blocked(f"{p} does not yet cover {len(short)} episodes this set needs")
    shared = dataset.load_shared(plan["episodes"])
    ds = dataset.build(shared, jload(own_p), jload(oth_p), int(spec["n"]), unit["set"], int(spec.get("first", 0)))
    dataset.save(ds, path)
    log(f"dataset built: {path}")


def unit_seed(unit: dict, root: Path, plan: dict, models: Models) -> None:
    from .loop import run_seed
    ensure_dataset(unit, root, plan)
    for _ in range(4):                          # the merged arm changes the base weights: reload and go on
        lm = models.get(unit)
        run_seed(lm, unit, root, log=log)
        if lm.clean:
            break
        models.drop()


def unit_probe(unit: dict, root: Path, plan: dict, models: Models) -> None:
    """Load the model, train a few steps and generate, and report memory and speed for sizing later jobs."""
    import random

    from .episodes import original_targets, plain_story, prompt_set, sample_names, sample_values
    from .train import train
    lm = models.get(unit)
    rng = random.Random(0)
    ex = []
    for name in sample_names(16, rng):
        v = sample_values(rng)
        ep = {"name": name, "orig": v, "texts": [plain_story(name, v) * 3] * 6}
        ps = dict(prompt_set(name))
        ex += [{"prompt": ps[pid], "target": t} for pid, t in original_targets(ep).items()]
    if str(models.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    info = train(lm, ex, epochs=1, bs=int(unit.get("bs", 16)), accum=int(unit.get("accum", 1)), log=log)
    ntok = sum(len(lm.prompt_ids(e["prompt"])) + len(lm.target_ids(e["target"])) for e in ex)
    log(f"probe {unit['tag']}: train {ntok / (time.time() - t):.0f} tokens/s, loss {info['loss']:.3f}; "
        f"{mem_report(models.device)}")
    t = time.time()
    lm.generate([e["prompt"] for e in ex[:64]], max_new_tokens=260, bs=32, sample=True, seed=1)
    log(f"probe {unit['tag']}: generate 64 x 260 tokens in {time.time() - t:.1f}s; {mem_report(models.device)}")


def unit_mech(unit: dict, root: Path, plan: dict, models: Models) -> None:
    """Mechanism experiments M1 to M3 and M6 on a finished seed (emw/mech.py). One job at a time per seed: two
    jobs whose plans both hold this unit must never write the same mech/ files at once."""
    from .loop import Blocked, Heartbeat, take_lock
    from .mech import run_mech
    sdir = Path(root) / unit["tag"] / unit["set"] / f"seed{unit['seed']}"
    if not sdir.exists():                       # nothing run for this seed yet: run_mech reports it as blocked
        run_mech(models.get(unit), unit, root, log=log)
        return
    lock = sdir / "mech.lock"
    if not take_lock(lock):
        raise Blocked(f"the mechanism unit for {sdir} is being run by another job")
    try:
        with Heartbeat(lock):
            run_mech(models.get(unit), unit, root, log=log)
    finally:
        lock.unlink(missing_ok=True)


def unit_drm(unit, root, plan, models):
    from .drm import run_drm
    run_drm(models.get(unit), unit, root, log=log)


def unit_text(unit: dict, root: Path, plan: dict, models: Models) -> None:
    """A9: the episodes kept as text notes and rewritten each cycle (emw/textstore.py); no adapter, no training."""
    from .textstore import run_textstore
    ensure_dataset(unit, root, plan)
    run_textstore(models.get(unit, adapter=False), unit, root, log=log)


def restart_after_fault(j: int, claims: Path, shared_q: bool, failed: int) -> None:
    """A GPU fault leaves this process's CUDA context unusable. Start the stream again as a fresh process: exec
    keeps the pid (the job script still waits on it), the open log and the job's clock (EMW_T0), so the GPU does
    not sit idle for the rest of the job. The unit that hit the fault gets one more try; after a second fault it
    is left to a later job. After MAX_RESTARTS restarts the stream stops."""
    n = int(os.environ.get("EMW_RESTARTS", "0"))
    if shared_q:
        mark = claims / f"{j}.faults"
        k = (int(mark.read_text() or 0) if mark.exists() else 0) + 1
        mark.write_text(str(k))
        if k < 2:
            (claims / f"{j}.claim").unlink(missing_ok=True)
        else:
            log(f"unit {j + 1} hit a GPU fault twice in this job; it is left to a later job")
    if n >= MAX_RESTARTS:
        log(f"GPU fault after {n} restarts: this stream stops")
        sys.stdout.flush()
        os._exit(5)
    log(f"GPU fault: this stream starts again as a fresh process (restart {n + 1} of at most {MAX_RESTARTS})")
    sys.stdout.flush()
    sys.stderr.flush()
    env = dict(os.environ, EMW_RESTARTS=str(n + 1), EMW_T0=repr(T0), EMW_FAILED=str(failed))
    os.execve(sys.executable, list(sys.orig_argv), env)


def unit_recog(unit: dict, root: Path, plan: dict, models: Models) -> None:
    """Recognition in several formats beside recall on a finished seed's saved adapters (emw/recog.py). One job at
    a time per seed."""
    from .loop import Blocked, Heartbeat, take_lock
    from .recog import run_recog
    sdir = Path(root) / unit["tag"] / unit["set"] / f"seed{unit['seed']}"
    if not (sdir / "consolidate" / "state.json").exists():
        raise Blocked(f"{sdir}: consolidate arm not run yet")
    lock = sdir / "recog.lock"
    if not take_lock(lock):
        raise Blocked(f"the recognition unit for {sdir} is being run by another job")
    try:
        with Heartbeat(lock):
            run_recog(models.get(unit), unit, root, plan, log=log)
    finally:
        lock.unlink(missing_ok=True)


def unit_storyenc(unit: dict, root: Path, plan: dict, models: Models) -> None:
    """Cycle 0 on the story texts only, then recall and recognition on those weights (emw/storyenc.py). One job
    at a time per seed."""
    from .loop import Blocked, Heartbeat, take_lock
    from .storyenc import run_storyenc
    sroot = Path(root) / unit["tag"] / unit["set"]
    if not (sroot / "dataset.json").exists():
        raise Blocked(f"{sroot}: no dataset yet")
    sdir = sroot / f"seed{unit['seed']}"
    sdir.mkdir(parents=True, exist_ok=True)
    lock = sdir / "storyonly.lock"
    if not take_lock(lock):
        raise Blocked(f"the stories-only unit for {sdir} is being run by another job")
    try:
        with Heartbeat(lock):
            run_storyenc(models.get(unit), unit, root, plan, log=log)
    finally:
        lock.unlink(missing_ok=True)


KINDS = {"score": unit_score, "seed": unit_seed, "probe": unit_probe, "mech": unit_mech, "drm": unit_drm,
         "text": unit_text, "recog": unit_recog, "storyenc": unit_storyenc}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--stream", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--expect-gpus", type=int, default=None)
    ap.add_argument("--hours", type=float, default=None, help="do not start a new unit after this many hours")
    ap.add_argument("--claims", default=None, help="folder for claim files, shared by the streams of one job")
    ap.add_argument("--deadline-hours", type=float, default=None,
                    help="hard end of the job: no new cycle starts if it would not finish before this")
    a = ap.parse_args()
    from .loop import Blocked, cuda_fault
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        log(f"GPUs bound by the scheduler: {os.environ['CUDA_VISIBLE_DEVICES']}")
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if a.expect_gpus is not None and n != a.expect_gpus:
        log(f"refusing: {n} GPUs visible, expected exactly {a.expect_gpus}")
        return 3
    device = a.device or (f"cuda:{a.stream}" if n else "cpu")
    if device.startswith("cuda") and int(device.split(":")[1]) >= n:
        log(f"refusing: device {device} is not among the {n} bound GPUs")
        return 3
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    root = Path(plan["root"])
    shared_q = "queue" in plan
    units = list(enumerate(plan["queue"] if shared_q else plan["streams"][a.stream]))
    claims = Path(a.claims) if a.claims else root / ".claims" / Path(a.plan).stem
    if shared_q:
        claims.mkdir(parents=True, exist_ok=True)
    models = Models(device)
    log(f"stream {a.stream} on {device}: {len(units)} units ({'shared queue' if shared_q else 'own list'}), output {root}")
    failed, deferred, stalls = int(os.environ.get("EMW_FAILED", "0")), [], 0     # carried over a restart
    # optional, for jobs that walk through several plans: wait less for units another job holds, and stop starting
    # units as soon as one of the stop files exists, skip units that failed twice (all unset: the behaviour is unchanged)
    max_stalls = int(os.environ.get("EMW_MAX_STALLS", "90"))
    stop_files = [Path(p) for p in os.environ.get("EMW_STOP_FILES", "").split(os.pathsep) if p]
    skip_units = {int(x) for x in os.environ.get("EMW_SKIP_UNITS", "").split(",") if x.strip()}   # 1-based, as logged
    while units or deferred:
        if not units:                           # only blocked units left: give the other stream time, then retry
            stalls += 1
            if stalls > max_stalls:
                log(f"giving up on {len(deferred)} units still blocked after {max_stalls} tries")
                break
            log(f"{len(deferred)} units blocked; retrying in 60 s")
            time.sleep(60)
            units, deferred = deferred, []
        j, unit = units.pop(0)
        if any(p.exists() for p in stop_files):
            log("stop file found; no new unit is started")
            break
        if j + 1 in skip_units:
            log(f"=== skipped unit {j + 1}: it failed twice before")
            continue
        if a.hours is not None and (time.time() - T0) / 3600 > a.hours:
            log("time budget reached; the rest is left for the next job")
            break
        if a.deadline_hours is not None:
            left_h = a.deadline_hours - (time.time() - T0) / 3600
            if unit["kind"] == "seed" and left_h < float(unit.get("min_hours", 1.0)):
                log(f"=== skipped unit {j + 1}: {left_h:.1f} h left, it needs at least {unit.get('min_hours', 1.0)} h")
                continue
            unit = {**unit, "deadline": T0 + a.deadline_hours * 3600}
        if shared_q and not unit.get("_mine"):
            try:                                   # atomic: exactly one stream gets each unit
                fd = os.open(claims / f"{j}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"stream {a.stream} pid {os.getpid()}".encode())
                os.close(fd)
                unit = {**unit, "_mine": True}
            except FileExistsError:
                continue
        name = f"{unit['kind']}:{unit.get('tag')}:{unit.get('set', '')}:seed{unit.get('seed', '')}"
        log(f"=== unit {j + 1} {name}")
        for attempt in (1, 2, 3):
            try:
                KINDS[unit["kind"]](unit, root, plan, models)
                log(f"=== done {name}; {mem_report(device)}")
                stalls = 0
                break
            except Blocked as e:
                log(f"=== deferred {name}: {e}")
                if shared_q:                       # release it, so the other stream may take it meanwhile
                    (claims / f"{j}.claim").unlink(missing_ok=True)
                    unit = {**unit, "_mine": False}
                deferred.append((j, unit))
                break
            except torch.cuda.OutOfMemoryError:
                models.drop()
                if attempt == 3 or int(unit.get("bs", 16)) <= 1:
                    failed += 1
                    log(f"=== OUT OF MEMORY {attempt} times, giving up on {name}")
                    break
                # same examples per optimiser step: half the batch, twice the accumulation (at most twice, so a
                # unit that ran out of memory late, e.g. on one long batch, still gets a second chance)
                unit = {**unit, "bs": max(1, int(unit.get("bs", 16)) // 2), "accum": 2 * int(unit.get("accum", 1)),
                        "gen_bs": max(4, int(unit.get("gen_bs", 32)) // 2),
                        "qa_bs": max(8, int(unit.get("qa_bs", 64)) // 2),
                        "mem_budget": float(unit.get("mem_budget", 3e9)) / 2}
                log(f"=== out of memory; retrying {name} with batch {unit['bs']} x {unit['accum']}")
            except Exception as e:  # noqa: BLE001  one broken unit must not leave the GPU idle
                failed += 1
                log(f"=== FAILED {name}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
                if cuda_fault(e):
                    restart_after_fault(j, claims, shared_q, failed)
                models.drop()
                break
    log(f"STREAM DONE ({failed} failed units)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
