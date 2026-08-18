# Assumptions register

Every number in this project is either **measured** (produced by a command in
this repo, on CUAD) or **assumed** (a plausible industry figure). Mixing the two
silently is how a portfolio project starts making claims it cannot defend, so
they are separated here.

## Measured on CUAD

| Number | Value | Produced by |
|---|---|---|
| Contracts | 510 | `cli prepare-data` |
| Candidate clause chunks | 41,892 | `cli prepare-data` |
| Chunks after negative sampling | 9,441 | `cli prepare-data` |
| Positive chunks | 3,164 | `cli prepare-data` |
| Clauses per contract | ~82 | 41,892 / 510 |
| Mean chunk length | 752 chars | `cli prepare-data` |
| Label imbalance | 5.7x | `cli prepare-data` |
| Baseline B macro-F1 | 0.705 | `cli baseline` |
| Model macro-F1, flag rate, recall | your run | `cli train` + `cli evaluate` |

## Assumed (change these and the ROI moves)

| Assumption | Value used | Basis | Confidence |
|---|---|---|---|
| Contracts reviewed per year | 500 | mid-size company | low - varies by orders of magnitude |
| Manual risk-scan time per contract | 90 min | commonly cited 1-3 hrs for a 20-40 page contract | medium |
| Blended lawyer cost | $350/hr | inside the commonly quoted $300-800 outside-counsel range, blended down for in-house time | medium |
| Minutes to read one clause | 0.5 | reading ~750 characters carefully enough to judge risk | medium |
| Skim efficiency on unflagged text | 60% | a reviewer still skims what the model did not flag; the saving is never 100% | low |
| One-off engineering cost | 40 hrs at $75/hr | the effort to build this repo | medium |
| Hosting cost | $0/month | a merged LoRA adapter runs on CPU | high |

## Assumptions inside the modelling

| Choice | Value | Why | What would change it |
|---|---|---|---|
| Chunk size | 250-1400 chars | matches the clause spans CUAD annotates (median span 196 chars, p90 587) | a long-context encoder would allow whole sections |
| Overlap rule for a positive label | 50% of a span, or 60 characters | rejects incidental brushes, still flags spans split across a cut | measured span-length distribution |
| Negative ratio | 2 negatives per positive | keeps training cheap and raises the share of confusable negatives | more compute would allow the natural balance |
| Hard-negative share | 50% | forces the model to learn the clause, not the surrounding vocabulary | ablation study |
| False-negative cost weights | high 5x, medium 2x, low 1x | round, documented numbers, not measured ones | real reviewer data on what a miss costs |
| Precision floor when tuning | 0.25 | below this the tool floods the reviewer and loses trust | reviewer feedback |
| pos_weight clip | 20 | unclipped, a rare label makes the model fire on almost anything | validation sweep |

## What is not measured at all

- Performance outside US commercial contracts from EDGAR filings.
- Performance on scanned or OCR'd documents.
- Whether a real reviewer is actually faster with the shortlist. This is the
  number that would matter most and it needs a user study, not a test set.
- Any fairness or bias audit.
