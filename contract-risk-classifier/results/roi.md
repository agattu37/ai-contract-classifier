## Business case

Every figure below is an assumption you can change, not a measurement of a real company. The model-derived inputs (flag rate, recall) come from the evaluation run in `results/`.

| Input | Value | Basis |
|---|---|---|
| Contracts reviewed per year | 500 | mid-size company, assumed |
| Manual risk-scan time per contract | 90 min | industry-typical for a 20-40 page commercial contract |
| Blended lawyer cost | $350/hr | blended in-house and outside counsel, assumed |
| Share of clauses flagged | 18% | measured on the test split |
| Model recall (macro) | 80% | measured on the test split |
| Skim efficiency on unflagged text | 60% | assumed; a reviewer still skims |
| One-off engineering cost | $3,000 | 40 hrs at $75/hr |

| Output | Value |
|---|---|
| Minutes saved per contract | 35 |
| Hours saved per year | 295 |
| Gross annual saving | $103,320 |
| Cost (year one) | $3,000 |
| **Net saving, year one** | **$100,320** |
| Payback period | 0.3 months |

### Sensitivity

| Hourly rate | Contracts/year | Hours saved | Net saving |
|---|---|---|---|
| $150 | 100 | 59 | $5,856 |
| $150 | 500 | 295 | $41,280 |
| $150 | 1,000 | 590 | $85,560 |
| $150 | 5,000 | 2,952 | $439,800 |
| $250 | 100 | 59 | $11,760 |
| $250 | 500 | 295 | $70,800 |
| $250 | 1,000 | 590 | $144,600 |
| $250 | 5,000 | 2,952 | $735,000 |
| $350 | 100 | 59 | $17,664 |
| $350 | 500 | 295 | $100,320 |
| $350 | 1,000 | 590 | $203,640 |
| $350 | 5,000 | 2,952 | $1,030,200 |
| $500 | 100 | 59 | $26,520 |
| $500 | 500 | 295 | $144,600 |
| $500 | 1,000 | 590 | $292,200 |
| $500 | 5,000 | 2,952 | $1,473,000 |
