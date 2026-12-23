"""Numbers of the tables that the revision added: the same choice answered with the value, a letter or a verdict; single claims at equal
margin of recall; single facts under the published prompts at every tested pass; the strict transfer test in detail and by set; the
training mixtures by population; recall by attribute. Everything is read from the saved results.

    python src/revision_numbers.py      prints the numbers
"""
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
FIN, SAV, N = J(ROOT / "results/numbers_final.json"), J(ROOT / "results/numbers_saved.json"), J(ROOT / "results/numbers_story.json")
FR, NA, P2, OB, SI = FIN["fresh"], FIN["natural"], FIN["practice2"], FIN["objective"], FIN["single"]
SIX = ("gemma-3-4b-it", "qwen3-8b", "gemma-3-12b-it", "llama-3.1-8b-it", "olmo-3-7b-it", "qwen3-14b")
THREE = ("gemma-3-12b-it", "qwen3-8b", "gemma-3-4b-it")           # the order of the strict-transfer table
NAME = {"gemma-3-4b-it": "Gemma~3 4B", "qwen3-8b": "Qwen3 8B", "gemma-3-12b-it": "Gemma~3 12B", "llama-3.1-8b-it": "Llama~3.1 8B", "olmo-3-7b-it": "OLMo~3 7B", "qwen3-14b": "Qwen3 14B"}
INJ = ROOT / "results/tests/inject"
REV = ROOT / "results/tests/final"
mean = lambda x: x["mean"] if isinstance(x, dict) else x


def same_sets(m, key):
    """A score of the new-people design, averaged over the sets on which the further tests of this model were run."""
    sets = list(FR[f"{m}|all"]["value"]["value_foil"]["sets"])
    return float(np.mean([SAV["new"][f"{m}|all|plain"][key]["sets"][s] for s in sets]))


def reply():
    """The same taught models and sets: the reply is the value itself, a letter, or a verdict."""
    out = {}
    for m in SIX:
        u = FR[f"{m}|all"]
        out[m] = {"sets": len(u["value"]["value_foil"]["sets"]), "recall": mean(u["recall"]["rec_new"]), "value": mean(u["value"]["value_foil"]), "value_greedy": mean(u["value"]["value_greedy"]),
                  "statement": mean(u["statement"]["stmt_foil"]), "letter": same_sets(m, "choice"), "verdict_pairs": same_sets(m, "single_pair"), "single": same_sets(m, "single_bal")}
    return out


def recall_before(m, sets):
    """Recall in the never-trained wording before practice, for the sets of the strict test (all 150 people of each set)."""
    out = {}
    for s in sets:
        f = sorted(INJ.glob(f"{m}/{s}_seed*/all/recall.json"))
        assert len(f) == 1, (m, s, f)
        out[s] = J(f[0])["wording3"]
    return out


def strict():
    """The strict transfer test in detail: the 50 test people, by kind of detail, before and after practice in checking, and the controls."""
    out = {}
    for key, u in P2.items():
        m, arm = key.split("|")
        d = {}
        for sub, name in (("new people, practised details", "practised"), ("new people, new details", "new")):
            a, b = u[sub], u["before, " + sub]
            d[name] = {"before": {k: mean(b[k]) for k in ("two_way", "single_bal", "single_tpr", "single_fpr")},
                       "after": {k: mean(a[k]) for k in ("two_way", "single_bal", "single_tpr", "single_fpr", "rec_w3", "lik")},
                       "sets": {s: {"before": b["two_way"]["sets"][s], "after": a["two_way"]["sets"][s], "bal_before": b["single_bal"]["sets"][s], "bal_after": a["single_bal"]["sets"][s],
                                    "recall_after": a["rec_w3"]["sets"][s]} for s in a["two_way"]["sets"]},
                       "gain": {k: u["minus before, " + sub][k] for k in ("two_way", "single_bal")}}
            if "minus recall_only, " + sub in u:
                d[name]["over_recall"] = {k: u["minus recall_only, " + sub][k] for k in ("two_way", "single_bal")}
        d["auc_after"] = mean(u["single_auc, new people"])
        d["known_after"] = mean(u["general"]["single_bal"])
        d["recall_before"] = recall_before(m, list(u["new people, practised details"]["two_way"]["sets"]))
        out[key] = d
    return out


def mixtures():
    """The training mixtures by population: the 100 people with yes/no items, and the 50 without."""
    out = {}
    for key, u in OB.items():
        out[key] = {pop: {k: mean(u[pop][k]) for k in ("rec_w3", "lik", "two_way", "single_bal", "single_tpr", "single_fpr", "single_bal_lure")} for pop in ("all", "with yes/no items", "without") if pop in u}
        out[key]["known"] = mean(u["general"]["single_bal"])
        out[key]["passes"] = u["passes"]
    return out


def davidson():
    """Single facts under the published prompts, at every pass that was tested: recall, acceptance of the true answer, pairs and balanced accuracy for four kinds of negative items."""
    kinds = (("real", "dav_reject_real", "dav_real_pair"), ("real_question", "dav_reject_real_question", "dav_real_question_pair"), ("other", "dav_reject_other", "dav_other_pair"), ("new", "dav_reject_new", "dav_new_pair"))
    out = {}
    for key, u in SI.items():
        out[key] = {}
        for p in ("dav01", "dav02", "dav03", "dav05", "dav12"):
            x = u[p]
            a = mean(x["dav_accept_true"])
            out[key][int(p[3:])] = {"recall": mean(x["dav_recall"]), "accept_true": a, "valid": mean(x["dav_valid"]),
                                    **{k: {"pair": mean(x[pk]), "balanced": (a + mean(x[rk])) / 2} for k, rk, pk in kinds}}
    return out


def margins():
    """Single claims by the margin of recall, with one definition for both kinds of facts: the true answer against the strongest of the other candidate values. Cells with fewer than 30 facts are left out."""
    out = {}
    for m in SIX:
        inj = {(b["from"], b["to"]): (b["n"], mean(b["single_bal"]), mean(b["two_way"])) for b in FR[f"{m}|all"]["bands"] if b["n"] >= 30}
        real = {(b["from"], b["to"]): (b["n"], mean(b["single_bal"])) for b in NA[m]["bands"] if b["n"] >= 30}
        out[m] = {"injected": inj, "real": real}
    return out


def recall_by_slot():
    """Recall in the never-trained wording by attribute, mean of the six models (sets of the further tests)."""
    by = {}
    for m in SIX:
        got = {}
        for p in sorted((REV / "fresh").glob(f"{m}/S*_all/recall.jsonl.gz")):
            for line in gzip.open(p, "rt", encoding="utf-8"):
                r = json.loads(line)
                got.setdefault(r["slot"], []).append(r["ok"]["w3"])
        for s, v in got.items():
            by.setdefault(s, []).append(float(np.mean(v)))
    return {s: float(np.mean(v)) for s, v in by.items()}


def headline():
    six = N["models"][:6]
    return {"recall": [x["all"]["recall"] for x in six], "single": [x["all"]["single"] for x in six], "auc": [x["all"]["auc"] for x in six], "pairs": [x["all"]["pairs"] for x in six],
            "kept": float(np.mean([v["wrong_claim"] for v in N["claim"].values()]))}


if __name__ == "__main__":
    f = lambda v: f"{v:.3f}"
    h = headline(); print("headline", {k: (f(min(v)), f(max(v))) if isinstance(v, list) else f(v) for k, v in h.items()})
    for m, r in reply().items():
        print("reply", m, {k: (v if k == "sets" else f(v)) for k, v in r.items()})
    for k, d in strict().items():
        print("strict", k, "before", {a: f(b) for a, b in d["practised"]["before"].items()}, "after", {a: f(b) for a, b in d["practised"]["after"].items()}, "| new details", f(d["new"]["before"]["two_way"]), "->", f(d["new"]["after"]["two_way"]),
              "bal", f(d["new"]["before"]["single_bal"]), "->", f(d["new"]["after"]["single_bal"]), "| auc", f(d["auc_after"]), "known", f(d["known_after"]), "recall before", {s: f(v) for s, v in d["recall_before"].items()})
    for k, d in mixtures().items():
        print("mix", k, {p: {a: f(b) for a, b in v.items() if a in ("rec_w3", "single_bal", "single_bal_lure", "two_way")} for p, v in d.items() if isinstance(v, dict) and p != "passes"}, "known", f(d["known"]), d["passes"])
    print("recall by slot", {s: f(v) for s, v in recall_by_slot().items()})
