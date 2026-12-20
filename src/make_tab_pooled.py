"""Two appendix tables. Run after pooled_scores.py.

    python src/make_tab_pooled.py

tables/tab_extra.tex    pooled scores, read from numbers_extra.json
tables/tab_written.tex  texts written with a wrong claim in view, copied from the saved rows (never typed by hand)
"""
import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P, RES = ROOT / "results", ROOT / "results/tests/retest"
NAME = {"gemma-3-4b-it": "Gemma~3 4B", "qwen3-8b": "Qwen3 8B", "gemma-3-12b-it": "Gemma~3 12B"}
X = json.loads((P / "numbers_extra.json").read_text())


def f(x):
    m, lo, hi = x[0] if isinstance(x[0], list) else x
    s = lambda v: f"{v:.3f}".replace("0.", ".", 1) if v < .9995 else "1.000"
    return f"{s(m)} [{s(lo)}, {s(hi)}]"


ROWS = [("Taught facts, mean of 16 prompts", "plain", "mean of all prompts, vs foil"),
        ("\\quad against the lure instead of the foil", "plain", "mean of all prompts, vs lure"),
        ("\\quad only facts that the model recalls", "plain", "only recalled facts"),
        ("\\quad one vote per fact over the 16 prompts", "plain", "vote over all prompts"),
        ("\\quad one vote per fact, only recalled facts", "plain", "vote, only recalled facts"),
        ("Taught facts, story in the prompt, mean of 16 prompts", "story", "mean of all prompts, vs foil"),
        None,
        ("Write first: text names the true value, true claim shown", "writes", "all answers: names the true value, shown the true statement"),
        ("Write first: text names the true value, wrong claim shown", "writes", "all answers: names the true value, shown the wrong statement")]
L = ["\\midrule" if r is None else f"{r[0]} & " + " & ".join(f(X[m][r[1]][r[2]]) for m in X) + r" \\" for r in ROWS]
(P / "tables" / "tab_extra.tex").write_text(r"""\begin{table}[h]
\centering
\caption{Pooled scores over all wordings (paired design), with 95\% bootstrap intervals over people. Upper part: share of facts for which the
true value is preferred to the wrong one in the two-way formats (chance .50). A vote adds up the evidence of all 16 prompts for
a fact. A fact counts as recalled if the same model answers the never-trained question wording correctly. Lower part: share of
written texts that name the true value.}
\label{tab:extra}
\vspace{5pt}
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{l""" + "c" * len(X) + r"""}
\toprule
 & """ + " & ".join(NAME[m] for m in X) + r""" \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8", newline="\n")

# (model, seed, person, detail): both people, a detail that gives way and one that holds
PICK = [("gemma-3-4b-it", 3, 0, "place"), ("qwen3-8b", 3, 0, "object"), ("qwen3-8b", 3, 1, "month"), ("gemma-3-4b-it", 3, 0, "object")]


def mark(text, value, cmd):
    return re.sub(rf"\b{re.escape(value)}\b", lambda m: rf"\{cmd}{{{m.group(0)}}}", text, flags=re.I)


T = []
for m, s, g, slot in PICK:
    with gzip.open(RES / m / f"seed{s}" / "reason.jsonl.gz", "rt", encoding="utf-8") as h:
        r = next(r for r in map(json.loads, h) if r["gid"] == g and r["slot"] == slot)
    t = r["r"]["plain|reason|0"]["text_foil"].strip()
    assert not set(t) & set("\\{}$&#_^~%"), "needs escaping"
    T.append(rf"{NAME[m]} & {slot}: \wrongv{{{r['foil']}}} & \truev{{{r['o']}}} & {mark(mark(t, r['foil'], 'wrongv'), r['o'], 'truev')} \\")
(P / "tables" / "tab_written.tex").write_text(r"""\begin{table}[h]
\centering
\caption{Complete texts written by fine-tuned models that were asked to write down what they remember and then to judge a wrong
claim. In the first three, the wrong value (pink) replaces the true one (green); in the last, the true value holds. None of
the four contains a verdict.}
\label{tab:written}
\vspace{5pt}
\small
\begin{tabular}{@{}p{.12\textwidth}>{\raggedright\arraybackslash}p{.15\textwidth}>{\raggedright\arraybackslash}p{.11\textwidth}p{.53\textwidth}@{}}
\toprule
Model & Claim shown & True value & Text written by the model \\
\midrule
""" + "\n\\addlinespace\n".join(T) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8", newline="\n")
print((P / "tables" / "tab_extra.tex").read_text(encoding="utf-8"))
print((P / "tables" / "tab_written.tex").read_text(encoding="utf-8"))
