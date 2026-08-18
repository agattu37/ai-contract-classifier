# AI Contract Risk Classifier

A LoRA fine-tuned transformer that reads a commercial contract clause by clause
and flags the ones falling into **10 legal risk categories**, wrapped in a demo
that estimates how much first-pass review time the shortlist saves.

Built on **CUAD** (Contract Understanding Atticus Dataset, The Atticus Project,
CC BY 4.0) — 510 real commercial contracts labelled by lawyers.

> **This is a triage tool, not legal advice.** It shortlists clauses for a human
> reviewer. Recall is not 100%, so it must never be the only thing between a
> company and a signature.

```
CUADv1.json (510 contracts, 41 expert categories)
   └─ map 41 research categories → 10 business risk labels        labels.py
   └─ segment each contract into clause-sized chunks              segmentation.py
   └─ label a chunk by character overlap with expert spans        data_prep.py
   └─ split by CONTRACT (never by chunk) → train/val/test         data_prep.py
        ├─ Baseline A: majority class          (the floor)        baselines.py
        ├─ Baseline B: TF-IDF + LogReg         (the real bar)     baselines.py
        └─ DistilBERT + LoRA, weighted BCE     (the model)        train.py
   └─ tune a threshold per category on validation only            thresholds.py
   └─ report per-category P/R/F1 + missed-clause counts on test   evaluate.py
   └─ risk score, time-saved estimate, Gradio demo               inference.py, app/
```

---

## Quickstart

```bash
pip install -r requirements.txt

python -m contract_risk.cli prepare-data --plot   # downloads CUAD, builds splits
python -m contract_risk.cli baseline              # ~5 s on CPU
python -m contract_risk.cli train                 # ~15-25 min on a free T4
python -m contract_risk.cli evaluate              # tunes thresholds, writes results/
python -m contract_risk.cli roi                   # business case
python app/app.py                                 # the demo
```

Or `make all`. Every number in this README was produced by those commands, in
that order. `PYTHONPATH=src` is set for you by the Makefile; set it yourself if
you run the module directly.

---

## The business problem

Commercial contracts go through legal review before signature, and a reviewer is
hunting for a specific short list of clauses: uncapped liability, auto-renewal
traps, IP assignments, exclusivity restrictions. A 20–40 page contract takes
roughly 1–3 hours to scan for these by hand, at blended counsel rates commonly
quoted in the $300–800/hour range, across hundreds or thousands of contracts a
year.

The realistic role for a model here is **first-pass triage**: point the reviewer
at the 15 clauses out of 80 that matter, so linear reading becomes targeted
reading. That is how legal-tech products in this space (Ironclad, Kira, Evisort)
position the capability, and it is why the asymmetry between error types drives
every modelling decision below — a false positive costs a reviewer a minute, a
false negative can cost more than the contract is worth.

---

## What the data actually looks like

CUAD is a **span-extraction QA** dataset, not a classification dataset. Each of
510 contracts appears with the full text (median ~33,000 characters) and 41
questions, and the clause category is hidden inside the question `id`:

```
"LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT__Document Name_0"
                                                       ^^^^^^^^^^^^^ the category
```

Converting that into clause-level multi-label data is most of the engineering in
this repo, and the three decisions that matter are documented at the top of
`segmentation.py` and `data_prep.py`:

| Decision | Why the obvious alternative is wrong |
|---|---|
| Segment contracts into ~750-char chunks and label by overlap | Using the whole contract as one input truncates away 99% of the document, including the labelled clause |
| Use the *same* segmentation at training and inference | Training on gold answer spans means every positive is a perfectly-trimmed clause, so the model learns the shape of the annotation and collapses in the demo |
| Split train/test **by contract** | Clauses in one contract share drafting language; a chunk-level split leaks near-duplicates across the boundary and inflates the score |

### Measured dataset (from `python -m contract_risk.cli prepare-data`)

| | |
|---|---|
| Contracts | 510 |
| Candidate clause chunks | 41,892 |
| Chunks after negative sampling | 9,441 |
| Positive chunks (≥1 risk label) | 3,164 |
| Multi-label chunks | 356 |
| Mean chunk length | 752 characters |
| Label imbalance (most vs least frequent) | 5.7× |
| Split (by contract) | 327 train / 70 validation / 70 test |

![Label distribution](results/label_distribution.png)

---

## The 10 risk labels, and why not 41

CUAD's 41 categories include metadata (Document Name, Parties, Agreement Date)
that is not risk, and several near-duplicates from a commercial point of view. So
the project defines 10 business risk labels and maps CUAD into them:

| # | Risk label | Severity | CUAD source categories |
|---|---|---|---|
| 1 | Uncapped Liability | high | Uncapped Liability |
| 2 | Liability Cap | high | Cap On Liability |
| 3 | Liquidated Damages | high | Liquidated Damages |
| 4 | Auto-Renewal | high | Renewal Term, Notice Period To Terminate Renewal |
| 5 | Termination for Convenience | medium | Termination For Convenience |
| 6 | Change of Control | medium | Change Of Control |
| 7 | Anti-Assignment | medium | Anti-Assignment |
| 8 | Non-Compete / Exclusivity | high | Non-Compete, Exclusivity, No-Solicit Of Customers |
| 9 | IP Ownership Transfer | high | Ip Ownership Assignment, Joint Ip Ownership |
| 10 | Governing Law | low | Governing Law |

**One deliberate omission.** Early drafts of this project listed
"Indemnification" as a label. CUAD does not annotate it. Training that label
would have produced a column of zeros, an undefined F1, and a claim in the README
that the code could not support. `tests/test_pipeline.py` asserts the taxonomy
only references categories that exist in CUAD, so this class of mistake cannot
come back.

Governing Law is included partly as a **control label**: it is frequent and
formulaic, so if the pipeline cannot learn it, the bug is in the pipeline rather
than in the hard categories.

---

## Why LoRA

Not because it is fashionable. Three specific reasons for *this* project:

1. **The free-tier constraint is real.** A T4 has ~15 GB and the session dies
   after a few hours. LoRA makes ~1% of parameters trainable, which shrinks the
   optimiser state by roughly the same factor. That freed memory is spent on
   sequence length (384 tokens, because clauses run long), not on a bigger batch.
2. **Small labelled dataset, narrow domain.** 6,682 training chunks is not enough
   to move 66M parameters without overfitting. Freezing the base model keeps its
   general English intact while the adapter learns legal phrasing.
3. **Swappable adapters.** One base model plus a few-megabyte adapter per use
   case is how you would actually ship per-jurisdiction or per-contract-type
   classifiers. The adapter in `models/lora-adapter/` is small enough to commit.

The counter-argument, which you should be able to give too: at DistilBERT's size,
full fine-tuning fits on a T4 anyway, and would probably score a point or two
higher. LoRA is the right call here for the session-length and multi-adapter
reasons, not because it is more accurate.

---

## Results

**Baselines are measured and reproducible.** The model row is filled in from
your own training run — this repo does not ship numbers it did not produce.

| Model | Macro-F1 | Micro-F1 | mAP | Subset accuracy |
|---|---|---|---|---|
| Baseline A — majority class | 0.000 | 0.000 | — | 0.664 |
| Baseline B — TF-IDF + LogReg | **0.705** | 0.732 | 0.768 | 0.814 |
| DistilBERT + LoRA @ 0.50 | _run `make train evaluate`_ | | | |
| DistilBERT + LoRA @ tuned thresholds | _run `make train evaluate`_ | | | |

Note the first row: predicting "no risk" for everything scores **66% subset
accuracy and 0.000 macro-F1**. That single line is why accuracy appears nowhere
else in this project.

### Baseline B per category (test split, 1,341 chunks / 70 unseen contracts)

| Risk category | Severity | Precision | Recall | F1 | Support | Missed (FN) |
|---|---|---|---|---|---|---|
| Uncapped Liability | high | 0.57 | 0.85 | 0.68 | 20 | 3 |
| Liability Cap | high | 0.78 | 0.75 | 0.76 | 88 | 22 |
| Liquidated Damages | high | 0.83 | 0.62 | 0.71 | 16 | 6 |
| Auto-Renewal | high | 0.64 | 0.75 | 0.69 | 28 | 7 |
| Termination for Convenience | medium | 0.62 | 0.71 | 0.66 | 34 | 10 |
| Change of Control | medium | 0.44 | 0.62 | 0.52 | 26 | 10 |
| Anti-Assignment | medium | 0.80 | 0.79 | 0.79 | 71 | 15 |
| Non-Compete / Exclusivity | high | 0.71 | 0.68 | 0.69 | 93 | 30 |
| IP Ownership Transfer | high | 0.59 | 0.55 | 0.57 | 53 | 24 |
| Governing Law | low | 0.97 | 0.99 | 0.98 | 69 | 1 |

**Reading this honestly.** Governing Law at 0.98 F1 is not an achievement — the
clause always says "governed by the laws of", and a bag of words finds it. The
interesting rows are the low ones. Change of Control (0.52) and IP Ownership
Transfer (0.57) are where phrasing varies most and where a bag-of-words model has
the least to grip; those are the categories a transformer should improve, and
they are the ones to look at first when your model finishes training. If your
fine-tuned model does not beat 0.705 macro-F1, report that. A negative result you
can explain is a stronger interview signal than a number you cannot.

`results/baseline_per_label.md`, `results/model_metrics.json` and
`results/evaluation_report.md` are regenerated by the commands above.

---

## Thresholds are a decision, not a default

0.5 is an arbitrary cut. `thresholds.py` tunes one threshold per category **on
the validation split only**, maximising F-beta where beta comes from the
category's severity:

- high severity → beta = 2.0 (recall weighted 4× precision)
- medium → beta = 1.5
- low → beta = 1.0

with a precision floor of 0.25, because a "detector" that flags everything
destroys reviewer trust faster than a missed clause does. Tuning on validation
and reporting on test is the difference between a real gain and a number you
cannot reproduce.

---

## Business case

`python -m contract_risk.cli roi` derives the saving from the pipeline's measured
flag rate and recall rather than from a wish, and prints a sensitivity table
because the honest answer is a range. Illustrative run at 500 contracts/year,
$350/hour, 18% flag rate, 80% recall:

| Output | Value |
|---|---|
| Minutes saved per contract | 35 |
| Hours saved per year | 295 |
| Gross annual saving | $103,320 |
| Cost, year one (40 eng hours) | $3,000 |
| **Net saving, year one** | **$100,320** |

Every input is an assumption, labelled as one, in `docs/ASSUMPTIONS.md`. Change
`--rate` or `--contracts` and the answer moves — which is the point. At 5
contracts a year the model correctly reports a **negative** return, and there is a
test asserting it can.

---

## Repo layout

```
src/contract_risk/
  labels.py         41 CUAD categories -> 10 business risk labels, with severity
  segmentation.py   clause chunking, shared by training and inference
  data_prep.py      CUAD -> labelled chunks, negative sampling, contract-grouped splits
  baselines.py      majority + TF-IDF/LogReg control group
  modeling.py       LoRA wiring, auto target-module detection, version-tolerant args
  train.py          weighted-BCE Trainer, Colab-safe checkpointing
  metrics.py        multi-label metrics, per-category reporting
  thresholds.py     severity-weighted per-category threshold tuning
  evaluate.py       reports, comparison tables, plots
  inference.py      ContractRiskAnalyzer: contract in, risk report out
  roi.py            transparent business case + sensitivity
  cli.py            one entrypoint for the whole pipeline
app/app.py          Gradio demo (v5 and v6 compatible, Spaces-ready)
tests/              59 tests, no GPU and no model download required
notebooks/          Colab walkthrough
docs/ASSUMPTIONS.md every number that is an assumption rather than a measurement
```

## Engineering notes worth knowing about

- **`transformers` v5 removed a lot of v4 arguments.** `evaluation_strategy`,
  `warmup_ratio`, `overwrite_output_dir` and others are gone, and
  `Trainer(tokenizer=…)` is now `processing_class=`. `modeling.py` filters
  arguments against the installed dataclass and renames known aliases, so this
  repo runs on both major versions and warns instead of crashing.
- **`load_best_model_at_end` requires matching eval and save strategies.** The
  common tutorial pairing of eval-per-epoch with save-per-N-steps raises a
  `ValueError` before training starts. This repo evaluates and saves on the same
  step interval, keeping the frequent checkpoints a free Colab session needs.
- **Multi-label labels must be floats.** `BCEWithLogitsLoss` on int64 targets
  fails deep inside the loss with an error that looks like a library bug.
- **`pos_weight` is clipped at 20.** Unclipped, a very rare label makes the model
  fire on almost anything.

## Limitations

- Trained on CUAD, which is US-centric commercial contracts from EDGAR filings.
  Performance on other jurisdictions or on scanned/OCR'd documents is unmeasured.
- Segmentation is rule-based. A contract with unusual formatting will be chunked
  worse, and every downstream number depends on the chunking.
- Negative sampling means the reported metrics describe a resampled distribution.
  On a whole contract, positives are rarer, so expect precision in the demo to
  differ from precision in the table.
- The risk score is a **sorting key** for a review queue, not a measurement of
  legal risk.
- No fairness or bias audit has been done. Real deployment would need one, plus a
  human-in-the-loop design and a clear statement that review is AI-assisted, not
  AI-decided.

## What I would do with more resources

Legal-domain base model (LegalBERT / InLegalBERT) or a long-context encoder such
as ModernBERT so a clause plus its surrounding section fits in one window;
learned segmentation instead of regex rules; span highlighting inside the flagged
clause so a reviewer sees *which words* triggered the flag; per-category
thresholds calibrated against real reviewer decisions rather than F-beta; an
active-learning loop where a lawyer corrects the shortlist and those corrections
are used for training.

## Licence and attribution

CUAD is © The Atticus Project, released under CC BY 4.0
(https://github.com/TheAtticusProject/cuad). Cite: Hendrycks, Burns, Chen,
Ball, *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review*,
NeurIPS 2021 (arXiv:2103.06268). The sample contract in `data/` is synthetic and
was written for this demo. Code in this repo is MIT licensed.
