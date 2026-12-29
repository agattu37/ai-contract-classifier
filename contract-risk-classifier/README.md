# AI Contract Risk Classifier

The project uses [CUAD](https://github.com/TheAtticusProject/cuad) annotations to identify ten types of contract language. Each clause receives a separate decision for each category. A reviewer can inspect the flags alongside the source contract.

## Held-out results

The **TF-IDF linear SVM with 96-word windows** scored **73.45% macro F1** and **75.87% micro F1**. Macro F1 gives each category equal weight. Micro F1 pools decisions across categories.

| Expanded split | Clauses | Contracts | Use |
|---|---:|---:|---|
| Training | 9,241 | 327 | Fit the vocabulary and ten classifiers |
| Validation | 1,418 | 70 | Compare models and select thresholds |
| Test | 1,341 | 70 | Score the frozen rule |
| Total | 12,000 | 467 | |

The [category report](svm_test_report.md) shows why human review matters. Governing Law reached 96.40% F1. Change of Control reached 51.72% F1, missing 11 of 26 examples and producing 17 false flags. IP Ownership Transfer missed 24 of 53 examples.

The splits share no contract IDs. Five test rows contain text that also appears in training or validation. These results apply to sampled clause chunks. Performance on entire unseen contracts may differ.

## How the model works

1. Segment contracts into chunks and assign labels from overlaps with annotated answer spans. Map the source categories using [labels.py](src/contract_risk/labels.py).
2. Fit binary TF-IDF features for single words and word pairs on training text. Train one class-balanced linear SVM per label.
3. For each label, score the whole clause and overlapping 96-word windows with a 48-word stride. Include a final window aligned to the end.
4. Average the whole-clause margin with the highest margin among the clause and its windows. Flag the category when the result exceeds −0.2. This is an SVM decision score, not a probability.

## Validation experiments

| Approach | Validation macro F1 | Protocol |
|---|---:|---|
| LegalBERT with LoRA | 32.56% | Fixed 0.5 threshold |
| DistilBERT with LoRA | 66.34% | Fixed 0.5 threshold |
| TF-IDF logistic regression | 71.12% | Fixed 0.5 threshold |
| DistilBERT and logistic regression | 71.95% | Grouped blend and cutoff selection |
| Whole-clause SVM | 74.22% | Mean over 100 grouped partitions |
| 48-word window SVM | 75.16% | Mean over 100 grouped partitions |
| 96-word window SVM | 75.36% | Mean over 100 grouped partitions |

The [stability experiment](window_stability.py) repeatedly divided the same 70 validation contracts into five groups. For each fixed window model, it selected the cutoff on four groups and scored the fifth. These repetitions measure sensitivity to the partition. They reuse the same contracts, and the neural checkpoints were selected using validation data.

## Reproduce the SVM benchmark

From the repository root, use Python 3.11 and the original `expanded-cuad-dataset` ZIP from [the expansion run](https://github.com/agattu37/ai-contract-classifier/actions/runs/52369387758). Save it unchanged as `contract-risk-classifier/data.zip`.

```bash
cd contract-risk-classifier
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0 pyarrow
python evaluate_frozen_svm.py data.zip
```

The [evaluator](evaluate_frozen_svm.py) verifies the ZIP digest, split counts, label order and contract separation. Exact replay requires the original archive, which GitHub Actions retains for a limited time. A regenerated or repackaged ZIP may have a different digest.

To repeat the window comparison, extract the dataset into `data/expanded` and the [DistilBERT results artifact](https://github.com/agattu37/ai-contract-classifier/actions/runs/52459902646) into `results`. The comparison scripts use the prediction archive to verify validation row alignment.

```bash
python compare_windows.py data/expanded results/adapter/validation_predictions.npz
python window_stability.py data/expanded results/adapter/validation_predictions.npz
```

## Run the SVM demo

The Gradio app uses the frozen window SVM. Its bundled NumPy archive contains the vocabulary, inverse document frequencies, coefficients, label names and intercepts. A local launch requires neither the training dataset nor a transformer download.

From `contract-risk-classifier` in a Python 3.11 virtual environment:

```bash
python -m pip install "gradio>=5,<7" scikit-learn==1.8.0 numpy==2.3.5
python app/app.py
```

Select **Load sample** and **Analyse contract**. The included sample produces 11 flagged clauses out of 20. Open the [additional filing checks](external_checks.md) for observed errors. Gradio processes text on the machine hosting the app. Avoid submitting confidential documents to shared instances.

To regenerate the weights from the original ZIP, install the benchmark dependencies and run `python export_demo_svm.py data.zip`. Only the training split is read. The LoRA experiments remain available separately through `python -m contract_risk.cli` with `PYTHONPATH=src` and the dependencies in `requirements.txt`.

## Risk labels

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

## Licence and attribution

CUAD © The Atticus Project, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project segments, samples and remaps the annotations. See Hendrycks, Burns, Chen and Ball, [CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review](https://arxiv.org/abs/2103.06268), NeurIPS 2021. The sample contract is synthetic. The code is MIT licensed.
