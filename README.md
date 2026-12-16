# Recall without Recognition

Code, data and saved results for the paper

**Recall without Recognition: Fine-Tuned Language Models Generate Injected Facts but Cannot Verify Them**<br>
Abdullah Mohammad, Mohamed bin Zayed University of Artificial Intelligence

![Overview of the study](results/figures/fig_teaser.png)

We teach three open language models (Gemma 3 4B, Qwen3 8B, Gemma 3 12B) 1,200 facts about 150 invented people,
written as short stories and trained in with LoRA. The models learn the facts: they answer questions in wordings never
seen in training, and their likelihoods prefer the true value. Yet when asked to **verify** the same facts, in five
formats, they do little better than chance and say "yes" to true and false statements almost equally often. With the
story in the prompt the same models verify almost perfectly, and recalling the answer and then comparing it as text also
works. Longer training, training on the stories alone, or retraining the models on their own recollections does not help.

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | The experiment package `emw/` (stories and questions, LoRA training, the self-training loop, the recognition tests, the localisation probes) and the analysis and figure scripts |
| `data/` | `episodes.json`: the invented people, their stories and their facts (the paper uses the first 150) |
| `results/` | Saved results behind the paper: recall and verification per model and seed, the self-training summary, and the figures |

## Setup

```bash
pip install -r requirements.txt
```

Training needs a CUDA GPU; the figures need only a CPU. The figures use Google Sans when its `.ttf` files are put in a
`fonts/` folder at the top of the repository (not included); otherwise they fall back to DejaVu Sans.

## Reproduce the figures from the saved results

```bash
python src/make_figures.py      # Figure 1 (overview) and Figure 2 (verification)
python src/make_fig_loop.py     # Figure 3 (self-training)
```

The figures and a `numbers*.json` file with every plotted value are written to `results/figures/`.

## Re-run the experiments

`src/plan.json` lists every unit behind the paper: base-model scores, training on the stories and five self-training
arms for three models and three seeds, the recognition tests, the stories-only control and the localisation probes.
Each work stream runs on one GPU, from the top of the repository:

```bash
PYTHONPATH=src python -m emw.run --plan src/plan.json --stream 0
```

New runs are written to `results/runs_new/`. The summaries are then built with

```bash
python src/recog_table.py RUNS_DIR results/recog/recog_table.json     # verification table (Figure 2)
python src/headline.py --root RUNS_DIR --set B --out results           # self-training tests (Figure 3)
python src/verify_ci.py --root RUNS_DIR --out results/verify_ci.json  # intervals over people, longer training
python src/h7a_holm.py RUNS_DIR OUT_DIR                                 # Holm-level interval for the anchor arm
python src/mech_summary.py --root RUNS_DIR --out OUT_DIR --probes      # localisation probes
python src/m3_tags.py OUT.json SEED_DIR [SEED_DIR ...]                 # tag-then-gain restoration
```

`verify_ci.py` also runs on the saved per-fact scores, with `--root results/runs`.

## Changes

- **17 December 2026.** Verification is weak but slightly above chance, and the text now says so; intervals resample
  people, because the three seeds share the same 150; longer training (the rehearsal arm) added as a control.

## License

MIT (see `LICENSE`). The models are used under their own licenses (Gemma terms of use; Apache 2.0 for Qwen3).
