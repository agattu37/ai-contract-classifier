# Start here

Two things are in this bundle.

1. **The guide** — `Build an AI Contract Risk Classifier — Guided Practice.pdf`
   (and the editable `.docx`). 119 pages, 7 modules, worked through in order.
   Read Module 0 first; it takes two minutes and explains how to use the rest.

2. **This repository** — the finished, tested code the guide walks you through.

## The honest way to use both

Do **not** read the guide with this repo open beside you, copying. You will
learn nothing and you will not be able to answer questions about it.

Do this instead, per module:

1. Read the module.
2. Write the code yourself, in a Colab notebook, from what you understood.
3. Only then open the matching file here and compare.
4. Where yours differs, work out which is better and write the reason in
   `decisions.md`. Sometimes yours will be better.

The files map onto the guide like this:

| Guide module | Files to compare against |
|---|---|
| 1 — Get the real data on screen | `src/contract_risk/labels.py`, `data_prep.py` (loading section) |
| 2 — Build a dataset you can defend | `segmentation.py`, `data_prep.py` |
| 3 — Build the control group | `baselines.py`, `metrics.py` |
| 4 — Fine-tune with LoRA | `modeling.py`, `train.py` |
| 5 — Evaluate under scrutiny | `evaluate.py`, `thresholds.py` |
| 6 — Turn it into a product | `inference.py`, `app/app.py`, `roi.py` |
| 7 — Package and tell the story | `README.md`, `tests/`, `docs/ASSUMPTIONS.md` |

## Run it end to end

```bash
pip install -r requirements.txt
export PYTHONPATH=src

python -m contract_risk.cli prepare-data --plot   # downloads CUAD, builds splits
python -m contract_risk.cli baseline              # ~5 s on CPU
python -m contract_risk.cli train                 # needs a GPU; ~15-25 min on a free T4
python -m contract_risk.cli evaluate              # tunes thresholds, writes results/
python -m contract_risk.cli roi
python app/app.py
```

Or `make all`. `notebooks/01_end_to_end_colab.ipynb` is the same thing as a Colab
notebook, which is the easier route if you do not have a GPU.

## What is already measured, and what is yours to fill in

The baseline numbers in `README.md` and `results/` are real: they were produced by
running the commands above on the actual CUAD dataset.

The **fine-tuned model numbers are deliberately blank.** They are yours to produce.
Do not fill them in with numbers from anywhere else — a figure you cannot reproduce
when asked is the single worst thing to be caught on in an interview.

## Two things to do on day one

- `git init`, then push this to your own GitHub as `contract-risk-classifier`.
  Update the clone URL in the Colab notebook to point at your fork.
- Start `decisions.md` in the repo root. Every time the guide says "write this
  down", it goes there. That file is where your interview answers come from.
