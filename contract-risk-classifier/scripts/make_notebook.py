"""Generate notebooks/01_end_to_end_colab.ipynb.

Kept as a script so the notebook is reproducible and reviewable in git diffs
instead of being a 4,000-line JSON blob nobody reads.
"""

from __future__ import annotations

import json
from pathlib import Path

MD = "markdown"
CODE = "code"


def cell(kind: str, source: str) -> dict:
    lines = source.strip("\n").split("\n")
    payload = {
        "cell_type": kind,
        "metadata": {},
        "source": [l + "\n" for l in lines[:-1]] + [lines[-1]],
    }
    if kind == CODE:
        payload["execution_count"] = None
        payload["outputs"] = []
    return payload


CELLS = [
    cell(MD, """
# AI Contract Risk Classifier — end-to-end on Colab free tier

**What you will have at the end:** a LoRA fine-tuned clause classifier, a
baseline to compare it against, per-category metrics, tuned thresholds, a
business case, and a working demo.

**Before you start:** set the runtime to a GPU.
*Runtime → Change runtime type → T4 GPU*. Everything except training also runs
on CPU.

Work through it in order. Each phase says what it is doing and what to look at
in the output — the looking is the part that turns this into something you can
talk about.
"""),
    cell(MD, "## Phase 0 — Setup\n\nColab already has torch. Reinstalling it wastes minutes of your session, so we only add what is missing."),
    cell(CODE, """
!pip install -q "transformers>=5.0,<6.0" "peft>=0.17,<1.0" "datasets>=4.0,<6.0" "accelerate>=1.1,<2.0" gradio

import torch, transformers, peft
print("torch       ", torch.__version__)
print("transformers", transformers.__version__)
print("peft        ", peft.__version__)
print("GPU         ", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none - training will be slow")
"""),
    cell(MD, """
### Mount Drive and clone the repo

Mounting Drive first is not optional on free Colab. Sessions disconnect, and
anything not written to Drive is gone. Checkpoints go there.
"""),
    cell(CODE, """
from google.colab import drive
drive.mount('/content/drive')

PROJECT_DIR = '/content/drive/MyDrive/contract-risk-classifier'
CHECKPOINT_DIR = f'{PROJECT_DIR}/checkpoints'

import os
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
print('checkpoints ->', CHECKPOINT_DIR)
"""),
    cell(CODE, """
# Replace with your fork once you have pushed it.
!git clone -q https://github.com/YOUR_USERNAME/contract-risk-classifier.git /content/repo || true
%cd /content/repo
import sys; sys.path.insert(0, '/content/repo/src')
!ls
"""),
    cell(MD, """
## Phase 1 — Look at the raw data before you touch it

Skipping this step is the single most common reason a project like this produces
a meaningless number. CUAD is **not** a classification dataset: it is 510
contracts with character spans, and the clause category is hidden inside the
question `id`.

Run the next cell and read the output properly.
"""),
    cell(CODE, """
from contract_risk.data_prep import load_cuad, category_from_qa_id

contracts = load_cuad()          # downloads CUAD v1 (~18 MB) on first run
c = contracts[0]
para = c['paragraphs'][0]

print('contracts        :', len(contracts))
print('title            :', c['title'])
print('context length   :', len(para['context']), 'characters')
print('questions        :', len(para['qas']))
print()
qa = para['qas'][0]
print('id               :', qa['id'])
print('parsed category  :', category_from_qa_id(qa['id']))
print('answers          :', qa['answers'])
"""),
    cell(MD, """
**Stop and notice three things:**

1. The context is tens of thousands of characters. A transformer reads a few
   hundred tokens. Something has to cut this up.
2. The label lives in the `id` string, after `__`. Parse it wrong and every
   label is wrong.
3. Answers are `{text, answer_start}` — character spans, not class labels.

**Your turn:** print the 41 category names and the number of contracts each one
appears in. You need this to decide which labels are even trainable.
"""),
    cell(CODE, """
from collections import Counter
counts = Counter()
for contract in contracts:
    for p in contract['paragraphs']:
        for qa in p['qas']:
            if qa['answers']:
                counts[category_from_qa_id(qa['id'])] += 1

for name, n in counts.most_common():
    print(f'{name:42s} {n:4d} contracts')
"""),
    cell(MD, """
Look for "Indemnification" in that list. It is not there.

That matters because the obvious label list for a contract-risk project includes
indemnification, and CUAD cannot support it. Training it would give you a column
of zeros and an F1 of nothing. The taxonomy in `labels.py` uses only categories
that exist, and there is a test that enforces it.
"""),
    cell(CODE, """
from contract_risk.labels import taxonomy_markdown, validate_taxonomy
validate_taxonomy()          # raises if the taxonomy references a fake category
print(taxonomy_markdown())
"""),
    cell(MD, """
## Phase 2 — Turn contracts into labelled clauses

This is the real engineering. Three decisions, all of which have a wrong answer
that looks fine:

| Decision | The wrong answer that looks fine |
|---|---|
| How to cut the contract | use the whole contract, let the tokenizer truncate |
| What text a positive example is | use the gold answer span |
| How to split train/test | split the chunks randomly |

The second one is the subtle one. If positives are gold spans, every positive is
a perfectly-trimmed clause and the model learns the shape of the annotation, not
the law. It scores brilliantly offline and falls apart in the demo. So the
training set and the demo use the *same* segmentation function.
"""),
    cell(CODE, """
from contract_risk.segmentation import segment_contract

chunks = segment_contract(para['context'])
print('chunks from this contract:', len(chunks))
print('mean chars:', round(sum(c.n_chars for c in chunks) / len(chunks)))
print()
print(chunks[8].clean()[:400])

# Offsets always index the original string - this is what makes labelling work.
assert para['context'][chunks[8].start:chunks[8].end] == chunks[8].text
print('\\noffsets check: OK')
"""),
    cell(CODE, """
from contract_risk.data_prep import PrepConfig, build_dataset, save_dataset

cfg = PrepConfig()          # every knob, in one printable object
df, stats = build_dataset(contracts, cfg)
save_dataset(df, stats, 'data/processed')

print(f"chunks           : {stats['n_chunks']:,}")
print(f"positives        : {stats['positive_chunks']:,}")
print(f"multi-label      : {stats['multi_label_chunks']:,}")
print(f"imbalance ratio  : {stats['imbalance_ratio']:.1f}x")
for split, info in sorted(stats['per_split'].items()):
    print(f"  {split:<11} {info['chunks']:>6,} chunks / {info['contracts']:>3} contracts")
"""),
    cell(MD, """
### Check the labels with your own eyes

Never trust a label pipeline you have not read the output of. Print a few
positives per category and ask: *would a lawyer agree this clause belongs to
this category?*
"""),
    cell(CODE, """
from contract_risk.labels import LABELS

for label in ['Uncapped Liability', 'Auto-Renewal', 'IP Ownership Transfer']:
    row = df[df[label] == 1].iloc[2]
    print('=' * 100)
    print('LABELS:', [l for l in LABELS if row[l] == 1])
    print(row['text'][:350])
"""),
    cell(MD, """
### Verify the split does not leak

One assertion, and it protects the credibility of every number that follows.
"""),
    cell(CODE, """
leak = df.groupby('contract_id')['split'].nunique()
assert (leak == 1).all(), 'a contract appears in more than one split'
print('no contract crosses a split boundary:', len(leak), 'contracts checked')
"""),
    cell(MD, """
## Phase 3 — Business-framed EDA

Do not plot label counts for their own sake. Every chart should answer a question
a stakeholder would ask.
"""),
    cell(CODE, """
from contract_risk.evaluate import plot_label_distribution
from IPython.display import Image

path = plot_label_distribution(stats, 'results/label_distribution.png')
Image(str(path))
"""),
    cell(MD, """
**Write the caption yourself, in business language.** Something like: "Liability
caps and exclusivity restrictions appear in the largest share of contracts, while
uncapped liability and liquidated damages are rarer — and rarity is exactly what
makes them easy to miss on a fast manual read."

Then note the consequence for modelling: with a 5.7x imbalance, accuracy is
useless and macro-F1 is the metric that treats the rare, expensive categories as
seriously as the common ones.
"""),
    cell(MD, """
## Phase 4 — Baselines first, model second

Building the baseline before the transformer is a discipline thing. If you train
the transformer first, you will be tempted to skip the control group when the
number looks good.

Two baselines: the floor (predict nothing) and the real bar (TF-IDF + logistic
regression). Both take seconds.
"""),
    cell(CODE, """
from contract_risk.baselines import run_baselines
from contract_risk.data_prep import load_splits
from contract_risk.metrics import per_label_markdown

splits = load_splits('data/processed')
baseline = run_baselines(splits, out_dir='results')

print('Baseline A (majority) :', baseline['majority']['summary'])
print('Baseline B (TF-IDF+LR):', baseline['tfidf_logreg']['summary'])
print()
print(per_label_markdown(baseline['tfidf_logreg']['per_label']))
"""),
    cell(MD, """
**The most instructive number in this entire notebook** is the majority
baseline's subset accuracy: about 0.66, with a macro-F1 of exactly 0.000.

Two thirds "accurate" while being completely useless. Write that down; it is the
answer to "why didn't you report accuracy?"

Now note the TF-IDF macro-F1. That is the number your transformer has to beat.
It will be around 0.70 — high, because legal boilerplate is full of giveaway
phrases. A transformer that only matches it has not earned its complexity.
"""),
    cell(CODE, """
# What is the baseline actually keying on? A free interpretability check.
from contract_risk.baselines import train_tfidf_baseline, top_features

vec, models = train_tfidf_baseline(splits['train'])
for label in ['Auto-Renewal', 'Governing Law', 'Change of Control']:
    print(f"{label:28s}", [w for w, _ in top_features(vec, models, label, 8)])
"""),
    cell(MD, """
## Phase 5 — LoRA fine-tuning

Now the model. Read the config before you run it: every value is a decision.

- `learning_rate=1e-3` looks enormous next to the usual `2e-5`. It is correct
  here: only the small LoRA matrices and a fresh classification head are
  learning, and both tolerate much larger steps than pretrained weights.
- `max_length=384` because clauses run longer than sentences.
- Evaluation and saving are on the **same step interval**. They have to be:
  `load_best_model_at_end` refuses to run if the two schedules differ, and the
  usual tutorial pairing of eval-per-epoch with save-per-N-steps crashes before
  training starts.
"""),
    cell(CODE, """
from contract_risk.modeling import ModelConfig, build_model
from contract_risk.train import TrainConfig, compute_pos_weights, build_trainer, tokenize_splits, save_run

model_cfg = ModelConfig(base_model='distilbert-base-uncased', max_length=384, lora_r=16)
train_cfg = TrainConfig(
    output_dir=f'{PROJECT_DIR}/models/lora-adapter',
    checkpoint_dir=CHECKPOINT_DIR,     # on Drive, so a disconnect is survivable
    epochs=6,
    learning_rate=1e-3,
    train_batch_size=16,
)

tokenizer, model = build_model(model_cfg)
model.print_trainable_parameters()
"""),
    cell(MD, """
Look at that percentage. Roughly 1% of parameters are trainable. That is the LoRA
claim, measured on your own model rather than quoted from a blog post — and it is
the number to give when someone asks what LoRA bought you.
"""),
    cell(CODE, """
tokenized = tokenize_splits(splits, tokenizer, model_cfg)
pos_weights = compute_pos_weights(splits['train'], train_cfg.max_pos_weight)

from contract_risk.labels import LABELS
for name, w in zip(LABELS, pos_weights):
    print(f'{name:30s} pos_weight {w:5.1f}')
"""),
    cell(MD, """
Those weights are the class-imbalance fix. A label present in 1% of chunks gets
its positive examples counted ~20x more heavily in the loss, so the model cannot
score well by predicting "no risk" forever. The clip at 20 stops the rarest label
from making the model fire on everything.
"""),
    cell(CODE, """
trainer = build_trainer(tokenized, tokenizer, model, train_cfg, pos_weights)
trainer.train()
"""),
    cell(CODE, """
metrics = trainer.evaluate()
for k, v in sorted(metrics.items()):
    if isinstance(v, float):
        print(f'{k:35s} {v:.4f}')

save_run(trainer, tokenizer, model_cfg, train_cfg, pos_weights)
"""),
    cell(MD, """
**If it disconnected:** re-run the setup cells, then pass
`resume=True` to pick up from the last checkpoint on Drive. This is why the
checkpoints went there.

**Watch for:** validation macro-F1 rising then flattening while training loss
keeps falling. That is overfitting, and with 6,682 training chunks it is a real
possibility. Early stopping is on, with patience of 3 evaluations.
"""),
    cell(MD, """
## Phase 6 — Evaluation, thresholds, and honesty

Aggregate scores hide what matters. The per-category table with the
missed-clause count is what a legal team would actually ask for.

Thresholds are tuned on **validation** and reported on **test**. Tuning on test
would inflate the number and you would not be able to reproduce it.
"""),
    cell(CODE, """
from contract_risk.evaluate import full_evaluation, predict_split, plot_per_label_f1
from contract_risk.inference import ContractRiskAnalyzer

analyzer = ContractRiskAnalyzer.from_pretrained(f'{PROJECT_DIR}/models/lora-adapter')

val_probs = predict_split(analyzer, splits['validation'])
test_probs = predict_split(analyzer, splits['test'])

results = full_evaluation(
    val_probs, splits['validation'], test_probs, splits['test'],
    out_dir='results', baseline_metrics=baseline,
)
print(open('results/evaluation_report.md').read())
"""),
    cell(CODE, """
plot_per_label_f1(
    results['test_tuned_thresholds']['per_label'],
    baseline['tfidf_logreg']['per_label'],
    'results/per_label_f1.png',
)
Image('results/per_label_f1.png')
"""),
    cell(CODE, """
from contract_risk.evaluate import plot_confusion_for_label
from contract_risk.metrics import apply_thresholds, labels_matrix

y_test = labels_matrix(splits['test'])
preds = apply_thresholds(test_probs, results['threshold_tuning']['thresholds'])
plot_confusion_for_label(y_test, preds, 'Uncapped Liability', 'results/cm_uncapped.png')
Image('results/cm_uncapped.png')
"""),
    cell(MD, """
**Write the analysis, not just the table.** Pick your two best and two worst
categories and say *why*, in terms of the language:

- formulaic clauses (Governing Law) are easy because the phrasing barely varies;
- Change of Control and IP Ownership are hard because the same legal effect is
  drafted twenty different ways.

Then say what you would do about it in production: keep human review most
vigilant exactly where recall is lowest. That sentence is the difference between
reporting a model and understanding one.
"""),
    cell(MD, """
## Phase 7 — Product: risk report and demo

The demo calls the same segmentation and the same thresholds as the evaluation.
That consistency is the whole reason `inference.py` exists as a module rather
than as code inside the app.
"""),
    cell(CODE, """
report = analyzer.analyze(open('data/sample_contract.txt').read())
print(report.summary_text())
print()
for f in report.findings:
    print(f'[clause {f.clause_index}] {", ".join(f.flags)}  ({f.max_severity})')
    print('   ', f.text[:160], '...')
"""),
    cell(CODE, """
from contract_risk.roi import ROIAssumptions, compute_roi, roi_markdown, sensitivity_table

# Feed the ROI model your *measured* numbers, not invented ones.
flag_rate = len(report.findings) / max(1, report.n_clauses)
recall = sum(r['recall'] for r in results['test_tuned_thresholds']['per_label']) / 10

a = ROIAssumptions(flag_rate=flag_rate, model_recall=recall)
print(roi_markdown(compute_roi(a), sensitivity_table(a)))
"""),
    cell(CODE, """
import sys
sys.argv = ['app']
exec(open('app/app.py').read().replace('__name__ == "__main__"', 'False'))
demo = build_demo()
demo.launch(share=True)     # temporary public link; use HF Spaces for a permanent one
"""),
    cell(MD, """
## Phase 8 — Before you call it done

Run the tests. They check the things that fail silently: category parsing,
segmentation offsets, the overlap rule, split leakage, threshold round-tripping.
"""),
    cell(CODE, """
!python -m pytest -q
"""),
    cell(MD, """
### Your checklist

- [ ] `results/` has the evaluation report, the plots, and `thresholds.json`
- [ ] The adapter and `run_metadata.json` are on Drive
- [ ] README results table filled in with **your** numbers
- [ ] Per-category analysis written in your own words, including the weak categories
- [ ] ROI recomputed from your measured flag rate and recall
- [ ] Demo screenshot or GIF in the README
- [ ] Deployed to a Hugging Face Space for a permanent link
- [ ] You can walk through the whole thing out loud in under two minutes

If your model did not beat the TF-IDF baseline, say so in the README and explain
what you think is limiting it. That is a stronger signal than a number you cannot
defend.
"""),
]


def main() -> None:
    notebook = {
        "cells": CELLS,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out = Path(__file__).resolve().parent.parent / "notebooks" / "01_end_to_end_colab.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"wrote {out} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
