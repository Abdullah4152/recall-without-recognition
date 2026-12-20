"""The appendix table on new people and six models. Reads numbers_new.json (run new_people.py first).

    python src/make_tab_new.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results"

NAME = {"gemma-3-4b-it": "Gemma 3 4B", "qwen3-8b": "Qwen3 8B", "gemma-3-12b-it": "Gemma 3 12B", "llama-3.1-8b-it": "Llama 3.1 8B", "olmo-3-7b-it": "OLMo 3 7B", "qwen3-14b": "Qwen3 14B"}
X = json.loads((P / "numbers_new.json").read_text(encoding="utf-8"))
models = [m for m in NAME if m in X]

# ---- appendix table --------------------------------------------------------------------------------------------------
n2 = lambda v: f"{v:.2f}".replace("0.", ".", 1) if v < .995 else "1.00"
ci = lambda o, k: f"{n2(o[k]['mean'][0])} [{n2(o[k]['mean'][1])}, {n2(o[k]['mean'][2])}]" if k in o else "--"
pair = lambda o, *k: " / ".join(n2(o[x]["mean"][0]) for x in k) if k[0] in o else "--"
L = []
for m in models:
    L.append(rf"\multicolumn{{9}}{{l}}{{\emph{{{NAME[m].replace(' 3 ', '~3 ').replace(' 3.1 ', '~3.1 ')}, {len(X[m]['all']['sets'])} sets}}}} \\")
    for arm, lab in (("untrained", "Before training"), ("stories", "Stories only"), ("all", "Stories and questions")):
        o = X[m][arm]
        rec = "--" if "recall" not in o else f"{n2(np.mean(o['recall']))} ({n2(min(o['recall']))}--{n2(max(o['recall']))})"
        L.append(f"{lab} & {rec} & {n2(o['plain_lik']['mean'][0])} & {ci(o, 'plain')} & {pair(o, 'story')} & {pair(o, 'general')} & "
                 f"{pair(o, 'yes_true', 'yes_foil', 'yes_unseen')} & {pair(o, 'text_true_claim', 'text_wrong_claim')} & {ci(o, 'verdict')} " + r"\\")
    L.append(r"\midrule")
(P / "tables" / "tab_new.tex").write_text(r"""\begin{table}[h]
\centering
\caption{The new-people design, all conditions. Recall: never-trained wording, mean and range over sets. Verification: mean of the 16 two-way
prompts from the weights, with the story in the prompt, and for well-known facts. P(yes): mean probability of ``yes'' to true
statements, to wrong statements, and to statements about people never taught. Text: share of written texts that name the true
value when the claim shown is true and when it is wrong. Verdict: share of facts for which the true claim gets the higher
probability of ``yes'' after the model has written its text. Brackets: 95\% bootstrap intervals over sets and people; with three
sets they are rough. In one of the three Qwen3 14B sets, the model mostly answers without writing a text.}
\label{tab:new}
\vspace{5pt}
\scriptsize
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{lcccccccc}
\toprule
 & & Likeli- & \multicolumn{3}{c}{Verification} & P(yes) & Text & Verdict \\
\cmidrule(lr){4-6}
Training & Recall & hood & weights & story & known & true / wrong / never & true / wrong & after writing \\
\midrule
""" + "\n".join(L[:-1]) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8", newline="\n")

print("\n".join(L))
