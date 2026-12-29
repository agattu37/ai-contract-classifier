# AI Contract Risk Classifier

This project flags clauses for human review across **10 contract risk categories**. A clause can carry several labels, such as a liability cap and an exception that exposes a party to uncapped liability.

The window-based linear SVM scored **73.45% macro F1** and **75.87% micro F1** on 1,341 held-out clauses from 70 contracts. The expanded CUAD dataset covers 12,000 clauses from 467 contracts.

[Full test report](contract-risk-classifier/svm_test_report.md) · [Reproduction instructions](contract-risk-classifier/README.md#reproduce-the-svm-benchmark) · [Evaluation code](contract-risk-classifier/evaluate_frozen_svm.py)

## Why score shorter passages?

A short provision can be easy to miss in a long clause. The classifier reads the whole clause and overlapping 96-word passages, then combines their scores. This improved average validation macro F1 from 74.22% to 75.36% across 100 repeated contract partitions.

The project also includes LoRA experiments with DistilBERT and LegalBERT. The [project guide](contract-risk-classifier/README.md) explains the model comparisons, data splits, limitations and [SVM demo](contract-risk-classifier/README.md#run-the-svm-demo). See the [four additional SEC filing checks](contract-risk-classifier/external_checks.md) for examples of missed and incorrect flags.

This is a research prototype for human review. It can miss important clauses and should not be used to clear a contract for signature.
