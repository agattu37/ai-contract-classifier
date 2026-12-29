# Expanded CUAD held-out evaluation

Binary TF-IDF + linear SVM, 96-word windows, 50% peak weight, strict cutoff −0.2.

9,241 training clauses, 1,418 validation clauses and 1,341 test clauses.
The 327 training, 70 validation and 70 test contracts have disjoint IDs.
Exact test texts also present in training or validation: 5 rows.

Validation selected the rule. Only training rows fitted the vectorizer and classifiers.
Scores describe this sampled clause dataset. DistilBERT and LegalBERT were excluded.

- Macro F1 73.45%
- Micro F1 75.87%

| Category | Precision | Recall | F1 | Support | Missed | False flags |
|---|---:|---:|---:|---:|---:|---:|
| Uncapped Liability | 61.54% | 80.00% | 69.57% | 20 | 4 | 10 |
| Liability Cap | 82.50% | 75.00% | 78.57% | 88 | 22 | 14 |
| Liquidated Damages | 90.91% | 62.50% | 74.07% | 16 | 6 | 1 |
| Auto-Renewal | 75.86% | 78.57% | 77.19% | 28 | 6 | 7 |
| Termination for Convenience | 68.42% | 76.47% | 72.22% | 34 | 8 | 12 |
| Change of Control | 46.88% | 57.69% | 51.72% | 26 | 11 | 17 |
| Anti-Assignment | 82.35% | 78.87% | 80.58% | 71 | 15 | 12 |
| Non-Compete / Exclusivity | 73.56% | 68.82% | 71.11% | 93 | 29 | 23 |
| IP Ownership Transfer | 74.36% | 54.72% | 63.04% | 53 | 24 | 10 |
| Governing Law | 95.71% | 97.10% | 96.40% | 69 | 2 | 3 |

Reproduce with scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3 and the original expanded-cuad-dataset ZIP from [run 52369387758](https://github.com/agattu37/ai-contract-classifier/actions/runs/52369387758).

`python evaluate_frozen_svm.py data.zip`
