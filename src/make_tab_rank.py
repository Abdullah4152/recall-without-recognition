"""Appendix table: adapter size and number of tellings (Gemma 3 4B), next to full fine-tuning. Run training_amount.py first.

    python src/make_tab_rank.py        -> results/tables/tab_rank.tex
"""
import json
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "results"
X = json.loads((P / "numbers_dose.json").read_text(encoding="utf-8"))
s = lambda v: "1.00" if v >= .995 else f"{v:.2f}".replace("0.", ".", 1)
ci = lambda x: f"{s(x[0])} [{s(x[1])}, {s(x[2])}]"
L = []
for k, name in (("r8", "LoRA, rank 8"), ("r32", "LoRA, rank 32"), ("r128", "LoRA, rank 128"), ("full2e-06", "All weights")):
    for t in (6, 30):
        g = X["groups"][f"{k}_t{t}"]
        assert g["seeds"] == 3, (k, t)
        mass = sum(X["dose"][f"{k}_t{t}_seed{i}"]["mass"][-1] for i in (1, 2, 3)) / 3
        L.append(f"{name if t == 6 else ''} & {t} & {', '.join(map(str, sorted(g['first_pass'])))} & {ci(g['taught_first'])} & {ci(g['taught_last'])} & {s(g['highest_taught_any_pass'])} & {s(g['known_min_from_first'])} & {s(mass)} \\\\")
(P / "tables" / "tab_rank.tex").write_text(r"""\begin{table}[h]
\centering
\caption{Adapter size and number of different tellings per person, Gemma~3 4B, three seeds each. Verification is the mean of four
two-way prompts (chance .50) with 95\% bootstrap intervals over people. ``90\% recall'': the pass at which each seed first recalls at
least 90\% of the facts. Highest: best single run after any pass. Well-known: lowest score of any run on well-known facts from that
pass on. Answer words: probability that the allowed answers to questions about taught facts receive together after ten passes.}
\label{tab:rank}
\vspace{5pt}
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lcccccccc}
\toprule
 & & & \multicolumn{3}{c}{Verification of taught facts} & & \\
\cmidrule(lr){4-6}
Training & Tellings & 90\% recall & at that pass & after ten passes & highest & Well-known & Answer words \\
\midrule
""".replace("{lcccccccc}", "{lccccccc}") + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8", newline="\n")
print("\n".join(L))
