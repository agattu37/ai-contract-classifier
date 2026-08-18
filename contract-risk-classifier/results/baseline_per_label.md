# Baseline B - TF-IDF + logistic regression (per category)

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
