# Recall without Recognition

Code, data and saved results for the paper

**Recall without Recognition: A Verification Gap in Fine-Tuned Language Models**<br>
Abdullah Mohammad, Mohamed bin Zayed University of Artificial Intelligence

![Overview of the study](results/figures/fig_teaser.png)

We teach six open language models (Gemma 3 4B and 12B, Qwen3 8B and 14B, Llama 3.1 8B, OLMo 3 7B) facts about invented
people, written as short stories, and read every fact back in two ways: by asking for it, and by asking whether a
statement about it is true.

- **Recall without recognition.** The models state more than nine in ten facts in a wording they never saw, yet judge
  true and wrong statements almost alike. The same models verify well-known facts almost perfectly in the same words,
  and they pick the true value when they may reply with the value itself: the gap opens where the answer must be a
  verdict or a label.
- **It is general.** The gap returns with new people in every run, six models, adapters of every size and full fine-tuning.
- **The facts are stored but not consulted.** Hidden states separate true from wrong versions better than the answers do,
  and a wrong claim in the question often replaces the stored value in what the model writes.
- **Each ability follows what was practised.** Trained on questions alone, a model recalls the facts and judges single
  claims at guessing level; trained on yes/no items alone, it judges the claims it practised and recalls almost nothing.
- **Checking can be taught.** Practice in checking about some people carries over to people who get no further training
  at all: claim pairs told apart rise from .62 to .82 in Gemma 3 12B.

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | `emw/`: stories and questions, LoRA training, the self-training loop. `checks/`: verification in five formats and four wordings, new people, training amount, practice, hidden-state probes. Run plans (`plan*.json`), analysis, figure and table scripts |
| `data/` | `episodes.json` and `people.json`: the invented people, their stories and facts. `people.json` (new-people runs) has the same first 416 people and facts and 344 more people; 27 stories of the first 416 have another wording there. `retellings.json`: 24 further tellings for the first 150 |
| `results/` | `tests/`: every saved answer behind the paper; `tests/final/` holds the last five experiments (new tests on the taught models, real facts, strict practice, training mixtures, single facts). `recog/`, `runs/`: recall and first-wording verification, self-training. `numbers_*.json`, `tables/`, `figures/`: what the paper shows |

## Setup

```bash
pip install -r requirements.txt
```

Training needs a CUDA GPU; everything below runs on a CPU. The figures use Google Sans when its `.ttf` files are put in a
`fonts/` folder at the top of the repository (not included); otherwise they fall back to DejaVu Sans.

## Reproduce the numbers, figures and tables from the saved results

Run from the top of the repository, in this order:

| Command | Gives |
|---|---|
| `python src/make_fig_fair.py` | the table of every format and wording, from `results/verification.csv` |
| `python src/pooled_scores.py`, then `make_tab_pooled.py` | pooled scores, examples of written texts |
| `python src/new_people.py`, then `make_tab_new.py` | new people in every run, six models |
| `python src/training_amount.py`, then `make_fig_dose.py`, `make_tab_rank.py` | full fine-tuning and adapter size |
| `python src/practice.py`, then `make_fig_repair.py` | practice and probe tables |
| `python src/final_numbers.py OUT.json results/tests/final` | the numbers of the last five experiments, as in `results/numbers_final.json` (under a minute) |
| `python src/make_figures_short.py`, then `make_figures.py` | Figures 3 to 5 and the appendix figures (training amount, probes); also earlier overview figures |
| `python src/revision_numbers.py` | the numbers of the tables on replies by value, equal margins of recall, single facts by pass, and the strict test in detail |
| `python src/make_figures_1_2.py` | Figures 1 and 2 |
| `python src/make_fig_loop.py` | self-training figure (an earlier analysis, not in the paper) |

`python src/verification_table.py results/tests OUT_DIR retest` computes `verification.csv` again from the saved answers
(under a minute; the bootstrap intervals can move by .01). Without `retest` it does the same for every experiment, which takes well over an hour.
Scripts after "then" start with `python src/` as well. `make_figures_short.py` also draws the two figures of a short
workshop version of the paper. For runs that were tested after every pass, `results/tests/dose` keeps the answers of the
two passes that the analysis reads and the summary of all others.

## Re-run the experiments

Each work stream runs on one GPU, from the top of the repository; finished work is skipped, so a command can be repeated.
Full fine-tuning uses two GPUs (`"devices": [0, 1]` in the plan).

```bash
PYTHONPATH=src python -m emw.run    --plan src/plan.json            --stream 0   # paired design: teach three models, self-training
PYTHONPATH=src python -m checks.run --plan src/plan_checks.json     --stream 0   # all tests on them, probes, training amount, practice
PYTHONPATH=src python -m checks.run --plan src/plan_new_people.json --stream 0   # new people in every run, six models
PYTHONPATH=src python -m checks.run --plan src/plan_final.json      --stream 0   # new tests, real facts, strict practice, training mixtures, single facts
```

New runs are written to `results/runs_new/` and `results/tests_new/`. The second plan reads the adapters that the first one
saves, and the new tests of the last plan read those of the third. The summaries of the first plan are built with

```bash
python src/recog_table.py RUNS_DIR results/recog/recog_table.json     # first-wording verification
python src/headline.py --root RUNS_DIR --set B --out results          # self-training tests
python src/verify_ci.py --root RUNS_DIR --out results/verify_ci.json  # intervals over people, longer training
python src/h7a_holm.py RUNS_DIR OUT_DIR                               # Holm-level interval for the anchor arm
python src/mech_summary.py --root RUNS_DIR --out OUT_DIR --probes     # localisation probes
python src/m3_tags.py OUT.json SEED_DIR [SEED_DIR ...]                # tag-then-gain restoration
```

`verify_ci.py` also runs on the saved per-fact scores, with `--root results/runs`.

## Changes

- **23 December 2026, revision.** No new runs. New tables from the saved results: the same choice answered with the value itself, with a letter and with
  a verdict; single claims at equal margin of recall for injected and real facts; the test of Davidson et al. at five points of training;
  the strict transfer test in detail and by set (`src/revision_numbers.py`, `results/tables/`).
- **23 December 2026.** Final version. Five more experiments, with their answers in `results/tests/final` and their numbers
  in `results/numbers_final.json`: new tests on the taught models (new question forms, value-balanced and never-taught
  wrong values, greedy verdicts, answers in the same chat), real facts from common to rare, practice in checking as a strict
  transfer test, training mixtures, and single facts taught by sentences only. Figures 1 and 2 are new: Figure 1 sets a
  finding of the paper beside a classic result on human memory, and Figure 2 shows the method in three stages.
- **21 December 2026.** Code and results of the full paper: four wordings per format, well-known and never-taught
  controls, new people in every run, three more models, adapter size and full fine-tuning, probes, practice in checking.
- **17 December 2026.** Verification is weak but slightly above chance, and the text now says so; intervals resample
  people, because the three seeds share the same 150; longer training (the rehearsal arm) added as a control.

## License

MIT (see `LICENSE`). The models are used under their own licenses (Gemma terms of use; Apache 2.0 for Qwen3 and OLMo 3;
the Llama 3.1 Community License).
