"""Tests for the parts that fail silently.

The philosophy here is worth stating in an interview: none of these tests check
that the model is accurate. They check that the *data is what the model thinks it
is*. Every bug that produces a plausible-but-wrong F1 lives in this file's
territory - a mis-parsed category name, an off-by-one span, a chunk-level split
that leaks a contract across train and test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from contract_risk import labels as L
from contract_risk.data_prep import (
    PrepConfig,
    build_dataset,
    category_from_qa_id,
    contract_to_rows,
    extract_spans,
    label_chunk,
    sample_negatives,
    split_by_contract,
)
from contract_risk.metrics import (
    apply_thresholds,
    labels_matrix,
    per_label_metrics,
    sigmoid,
    summary_metrics,
)
from contract_risk.roi import ROIAssumptions, compute_roi, sensitivity_table
from contract_risk.segmentation import Chunk, overlap_chars, segment_contract
from contract_risk.thresholds import (
    load_thresholds,
    save_thresholds,
    tune_threshold_for_label,
    tune_thresholds,
)

# ---------------------------------------------------------------------------
# Fixtures: a synthetic contract shaped exactly like a CUAD record.
# ---------------------------------------------------------------------------

CLAUSE_CAP = (
    "11. LIMITATION OF LIABILITY. Except as expressly set out in this Section 11, "
    "the total aggregate liability of either party arising out of or in connection "
    "with this Agreement shall not exceed the total fees paid by Customer in the "
    "twelve (12) months preceding the claim."
)
CLAUSE_RENEWAL = (
    "3. TERM AND RENEWAL. The initial term of this Agreement is two (2) years and "
    "shall automatically renew for successive one (1) year periods unless either "
    "party gives written notice of non-renewal at least ninety (90) days prior to "
    "the end of the then-current term."
)
CLAUSE_BORING = (
    "18. NOTICES. All notices under this Agreement shall be sent to the addresses "
    "set out on the signature page and shall be deemed received on the second "
    "business day after posting by recorded delivery."
)


def make_contract() -> dict:
    """Build a CUAD-shaped record whose spans we know the exact offsets of."""
    text = "\n\n".join([CLAUSE_CAP, CLAUSE_RENEWAL, CLAUSE_BORING])
    cap_start = text.index("the total aggregate liability")
    cap_text = text[cap_start : text.index("preceding the claim.") + len("preceding the claim.")]
    renewal_start = text.index("shall automatically renew")
    renewal_text = text[renewal_start : text.index("then-current term.") + len("then-current term.")]
    return {
        "title": "TESTCO_AGREEMENT",
        "paragraphs": [
            {
                "context": text,
                "qas": [
                    {
                        "id": "TESTCO_AGREEMENT__Cap On Liability_0",
                        "question": "...Cap On Liability...",
                        "answers": [{"text": cap_text, "answer_start": cap_start}],
                    },
                    {
                        "id": "TESTCO_AGREEMENT__Renewal Term_0",
                        "question": "...Renewal Term...",
                        "answers": [{"text": renewal_text, "answer_start": renewal_start}],
                    },
                    {
                        "id": "TESTCO_AGREEMENT__License Grant_0",
                        "question": "...License Grant...",
                        "answers": [
                            {"text": CLAUSE_BORING[:120], "answer_start": text.index(CLAUSE_BORING)}
                        ],
                    },
                    {
                        "id": "TESTCO_AGREEMENT__Uncapped Liability_0",
                        "question": "...Uncapped Liability...",
                        "answers": [],
                    },
                ],
            }
        ],
    }


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------


def test_taxonomy_only_references_real_cuad_categories():
    """A typo here silently produces an all-zero label column."""
    L.validate_taxonomy()


def test_every_label_has_a_source_category():
    for category in L.RISK_CATEGORIES:
        assert category.cuad_categories, f"{category.name} has no CUAD source"


def test_indemnification_is_not_claimed_as_a_label():
    """CUAD does not annotate Indemnification; promising it would be a fake label."""
    assert "Indemnification" not in L.LABELS
    assert "Indemnification" not in L.CUAD_CATEGORIES


def test_label_order_is_stable_and_consistent():
    assert len(L.LABELS) == L.NUM_LABELS
    assert [L.ID2LABEL[i] for i in range(L.NUM_LABELS)] == list(L.LABELS)
    assert all(L.LABEL2ID[name] == i for i, name in enumerate(L.LABELS))


def test_severity_drives_recall_weighting():
    assert L.BY_NAME["Uncapped Liability"].fbeta > L.BY_NAME["Governing Law"].fbeta
    assert L.fn_cost_of("Uncapped Liability") > L.fn_cost_of("Governing Law")


# ---------------------------------------------------------------------------
# Parsing CUAD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "qa_id,expected",
    [
        ("LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT__Document Name_0", "Document Name"),
        ("FOO__Cap On Liability", "Cap On Liability"),
        ("FOO__Notice Period To Terminate Renewal_12", "Notice Period To Terminate Renewal"),
        ("A__B__Rofr/Rofo/Rofn_3", "Rofr/Rofo/Rofn"),
    ],
)
def test_category_from_qa_id(qa_id, expected):
    assert category_from_qa_id(qa_id) == expected


def test_category_parser_covers_every_cuad_category():
    """Round-trip all 41 names through the id format they arrive in."""
    for name in L.CUAD_CATEGORIES:
        assert category_from_qa_id(f"SOME_CONTRACT-EX-10__{name}_0") == name


def test_extract_spans_separates_target_from_other():
    spans = extract_spans(make_contract())
    assert set(spans.target_spans) == {"Liability Cap", "Auto-Renewal"}
    assert len(spans.other_spans) == 1  # the License Grant annotation
    # Offsets must point at the real text.
    start, end = spans.target_spans["Liability Cap"][0]
    assert "aggregate liability" in spans.text[start:end]


def test_empty_answers_produce_no_spans():
    spans = extract_spans(make_contract())
    assert "Uncapped Liability" not in spans.target_spans


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def test_segmentation_offsets_map_back_to_the_original_text():
    text = "\n\n".join([CLAUSE_CAP, CLAUSE_RENEWAL, CLAUSE_BORING])
    for chunk in segment_contract(text):
        assert text[chunk.start : chunk.end] == chunk.text


def test_segmentation_respects_max_chars():
    text = ("This is a long sentence about obligations and liabilities. " * 200)
    chunks = segment_contract(text, min_chars=200, max_chars=800)
    assert chunks
    assert all(c.n_chars <= 800 for c in chunks)


def test_segmentation_covers_the_document_without_gaps_in_content():
    text = "\n\n".join([CLAUSE_CAP, CLAUSE_RENEWAL, CLAUSE_BORING])
    chunks = segment_contract(text)
    joined = " ".join(c.clean() for c in chunks)
    for probe in ("aggregate liability", "automatically renew", "recorded delivery"):
        assert probe in joined


def test_segmentation_handles_degenerate_input():
    assert segment_contract("") == []
    assert segment_contract("   \n\n  \t ") == []
    assert len(segment_contract("Short.")) == 1


def test_single_enormous_sentence_is_still_split():
    text = "word " * 3000  # no sentence punctuation at all
    chunks = segment_contract(text, max_chars=500)
    assert all(c.n_chars <= 500 for c in chunks)
    assert len(chunks) > 1


def test_clean_collapses_whitespace_but_offsets_are_untouched():
    text = "The  parties\n   agree   to\tthe following terms and conditions here."
    chunk = segment_contract(text)[0]
    assert "  " not in chunk.clean()
    assert text[chunk.start : chunk.end] == chunk.text


@pytest.mark.parametrize(
    "a,b,expected",
    [((0, 10), (5, 15), 5), ((0, 10), (10, 20), 0), ((0, 10), (2, 4), 2), ((5, 6), (0, 100), 1)],
)
def test_overlap_chars(a, b, expected):
    assert overlap_chars(a, b) == expected


# ---------------------------------------------------------------------------
# Labelling
# ---------------------------------------------------------------------------


def test_label_chunk_assigns_the_right_categories():
    contract = make_contract()
    spans = extract_spans(contract)
    text = spans.text
    cfg = PrepConfig()

    cap_chunk = Chunk(CLAUSE_CAP, text.index(CLAUSE_CAP), text.index(CLAUSE_CAP) + len(CLAUSE_CAP))
    labels, hard = label_chunk(cap_chunk, spans, cfg)
    assert labels[L.LABEL2ID["Liability Cap"]] == 1
    assert labels[L.LABEL2ID["Auto-Renewal"]] == 0
    assert hard is False


def test_unannotated_chunk_overlapping_another_category_is_a_hard_negative():
    contract = make_contract()
    spans = extract_spans(contract)
    text = spans.text
    start = text.index(CLAUSE_BORING)
    chunk = Chunk(CLAUSE_BORING, start, start + len(CLAUSE_BORING))
    labels, hard = label_chunk(chunk, spans, PrepConfig())
    assert sum(labels) == 0
    assert hard is True, "a License Grant annotation should mark this a hard negative"


def test_tiny_overlap_does_not_create_a_label():
    """A two-character brush from a neighbouring clause must not label a chunk."""
    spans = extract_spans(make_contract())
    text = spans.text
    cap_start, cap_end = spans.target_spans["Liability Cap"][0]
    # A chunk that ends 2 characters into the cap span.
    chunk = Chunk(text[cap_start - 50 : cap_start + 2], cap_start - 50, cap_start + 2)
    labels, _ = label_chunk(chunk, spans, PrepConfig())
    assert labels[L.LABEL2ID["Liability Cap"]] == 0


def test_large_overlap_creates_a_label_even_when_the_span_straddles_a_cut():
    spans = extract_spans(make_contract())
    cap_start, cap_end = spans.target_spans["Liability Cap"][0]
    cfg = PrepConfig()
    # Contains only the first 80 chars of the span: under 50% coverage, but over
    # the character floor, so it should still be flagged for review.
    chunk = Chunk(spans.text[cap_start : cap_start + 80], cap_start, cap_start + 80)
    labels, _ = label_chunk(chunk, spans, cfg)
    assert cap_end - cap_start > 160, "fixture must have a span longer than 2x the floor"
    assert labels[L.LABEL2ID["Liability Cap"]] == 1


def test_multi_label_chunk_is_possible():
    """A chunk covering two annotated categories must get both labels."""
    spans = extract_spans(make_contract())
    text = spans.text
    chunk = Chunk(text, 0, len(text))  # the whole document as one chunk
    labels, _ = label_chunk(chunk, spans, PrepConfig())
    assert labels[L.LABEL2ID["Liability Cap"]] == 1
    assert labels[L.LABEL2ID["Auto-Renewal"]] == 1
    assert sum(labels) == 2


def test_contract_to_rows_produces_wellformed_rows():
    rows = contract_to_rows(make_contract(), PrepConfig())
    assert rows
    for row in rows:
        assert len(row["labels"]) == L.NUM_LABELS
        assert row["n_labels"] == sum(row["labels"])
        assert set(row) >= {"contract_id", "text", "char_start", "char_end", "labels"}


# ---------------------------------------------------------------------------
# Negative sampling and splitting
# ---------------------------------------------------------------------------


def test_sample_negatives_keeps_all_positives_and_respects_the_ratio():
    import random

    rows = (
        [{"n_labels": 1, "is_hard_negative": False, "i": i} for i in range(100)]
        + [{"n_labels": 0, "is_hard_negative": True, "i": i} for i in range(200)]
        + [{"n_labels": 0, "is_hard_negative": False, "i": i} for i in range(500)]
    )
    kept = sample_negatives(rows, PrepConfig(negative_ratio=2.0), random.Random(0))
    positives = [r for r in kept if r["n_labels"] > 0]
    negatives = [r for r in kept if r["n_labels"] == 0]
    assert len(positives) == 100
    assert len(negatives) == 200
    # Half the negatives should be the confusable ones.
    assert sum(1 for r in negatives if r["is_hard_negative"]) == 100


def test_sample_negatives_tops_up_when_hard_negatives_are_scarce():
    import random

    rows = (
        [{"n_labels": 1, "is_hard_negative": False} for _ in range(50)]
        + [{"n_labels": 0, "is_hard_negative": True} for _ in range(5)]
        + [{"n_labels": 0, "is_hard_negative": False} for _ in range(500)]
    )
    kept = sample_negatives(rows, PrepConfig(negative_ratio=2.0), random.Random(0))
    assert sum(1 for r in kept if r["n_labels"] == 0) == 100


def test_split_is_by_contract_so_no_contract_appears_in_two_splits():
    ids = [f"contract_{i}" for i in range(100) for _ in range(5)]
    assignment = split_by_contract(ids, PrepConfig())
    by_split: dict[str, set[str]] = {}
    for cid, split in assignment.items():
        by_split.setdefault(split, set()).add(cid)
    assert set(by_split) == {"train", "validation", "test"}
    assert not by_split["train"] & by_split["test"]
    assert not by_split["train"] & by_split["validation"]
    assert not by_split["validation"] & by_split["test"]


def test_split_is_deterministic_for_a_fixed_seed():
    ids = [f"c{i}" for i in range(50)]
    a = split_by_contract(ids, PrepConfig(seed=7))
    b = split_by_contract(ids, PrepConfig(seed=7))
    c = split_by_contract(ids, PrepConfig(seed=8))
    assert a == b
    assert a != c


def test_build_dataset_end_to_end_on_a_synthetic_contract():
    contracts = []
    for i in range(20):
        contract = make_contract()
        contract["title"] = f"TESTCO_{i}"
        for qa in contract["paragraphs"][0]["qas"]:
            qa["id"] = qa["id"].replace("TESTCO_AGREEMENT", f"TESTCO_{i}")
        contracts.append(contract)

    df, stats = build_dataset(contracts, PrepConfig())
    assert stats["n_contracts"] == 20
    assert stats["n_chunks"] == len(df)
    assert set(df["split"]) <= {"train", "validation", "test"}
    assert list(L.LABELS) == [c for c in df.columns if c in L.LABELS]
    # No contract crosses a split boundary.
    per_contract_splits = df.groupby("contract_id")["split"].nunique()
    assert (per_contract_splits == 1).all()
    # The label columns agree with the packed vector.
    unpacked = df[list(L.LABELS)].to_numpy()
    packed = np.array(df["labels"].tolist())
    assert (unpacked == packed).all()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_sigmoid_is_stable_at_extremes():
    values = sigmoid(np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0]))
    assert np.all(np.isfinite(values))
    assert values[0] == pytest.approx(0.0)
    assert values[2] == pytest.approx(0.5)
    assert values[4] == pytest.approx(1.0)
    assert np.all(np.diff(values) >= 0)


def test_apply_thresholds_accepts_a_scalar_or_a_vector():
    probs = np.array([[0.4, 0.6], [0.7, 0.2]])
    assert (apply_thresholds(probs, 0.5) == np.array([[0, 1], [1, 0]])).all()
    assert (apply_thresholds(probs, [0.3, 0.65]) == np.array([[1, 0], [1, 0]])).all()


def test_apply_thresholds_rejects_a_wrong_length_vector():
    with pytest.raises(ValueError):
        apply_thresholds(np.zeros((2, 3)), [0.5, 0.5])


def test_all_negative_predictor_scores_zero_f1_but_high_subset_accuracy():
    """The reason accuracy is never reported in this project."""
    y_true = np.zeros((100, 10), dtype=int)
    y_true[:5, 0] = 1
    y_pred = np.zeros_like(y_true)
    summary = summary_metrics(y_true, y_pred)
    assert summary["f1_macro"] == 0.0
    assert summary["subset_accuracy"] == 0.95


def test_per_label_metrics_counts_false_negatives():
    y_true = np.array([[1, 0], [1, 0], [0, 1]])
    y_pred = np.array([[1, 0], [0, 0], [0, 0]])
    rows = per_label_metrics(y_true, y_pred, labels=["A", "B"])
    assert rows[0]["false_negatives"] == 1
    assert rows[0]["true_positives"] == 1
    assert rows[1]["false_negatives"] == 1


def test_per_label_metrics_uses_the_project_label_names_by_default():
    y = np.zeros((4, L.NUM_LABELS), dtype=int)
    rows = per_label_metrics(y, y)
    assert [r["label"] for r in rows] == list(L.LABELS)
    assert all("severity" in r for r in rows)


def test_labels_matrix_reads_columns_in_canonical_order():
    df = pd.DataFrame({name: [1 if i == 0 else 0] for i, name in enumerate(L.LABELS)})
    matrix = labels_matrix(df)
    assert matrix.shape == (1, L.NUM_LABELS)
    assert matrix[0, 0] == 1 and matrix[0, 1:].sum() == 0


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------


def test_threshold_tuning_finds_a_separating_cut():
    rng = np.random.default_rng(0)
    y = np.array([0] * 200 + [1] * 50)
    probs = np.concatenate([rng.uniform(0.0, 0.4, 200), rng.uniform(0.6, 1.0, 50)])
    threshold, score = tune_threshold_for_label(y, probs, beta=1.0)
    assert 0.4 <= threshold <= 0.6
    assert score > 0.95


def test_recall_weighted_beta_lowers_the_threshold():
    """The mechanism behind 'high severity means catch more, tolerate noise'."""
    rng = np.random.default_rng(1)
    y = np.array([0] * 300 + [1] * 40)
    probs = np.concatenate([rng.uniform(0.0, 0.6, 300), rng.uniform(0.3, 1.0, 40)])
    precision_weighted, _ = tune_threshold_for_label(y, probs, beta=0.5)
    recall_weighted, _ = tune_threshold_for_label(y, probs, beta=2.0)
    assert recall_weighted <= precision_weighted


def test_tune_thresholds_returns_one_threshold_per_label_in_order():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=(300, L.NUM_LABELS))
    probs = rng.uniform(size=(300, L.NUM_LABELS))
    result = tune_thresholds(y, probs)
    assert len(result["thresholds"]) == L.NUM_LABELS
    assert [d["label"] for d in result["detail"]] == list(L.LABELS)


def test_threshold_for_a_label_with_no_positives_falls_back_to_half():
    y = np.zeros(50, dtype=int)
    threshold, score = tune_threshold_for_label(y, np.random.default_rng(3).uniform(size=50), beta=1.0)
    assert threshold == 0.5
    assert score == 0.0


def test_thresholds_round_trip_by_name_not_position(tmp_path):
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, size=(200, L.NUM_LABELS))
    probs = rng.uniform(size=(200, L.NUM_LABELS))
    result = tune_thresholds(y, probs)
    path = save_thresholds(result, tmp_path / "thresholds.json")

    loaded = load_thresholds(path)
    assert loaded == pytest.approx(result["thresholds"])
    # Ask for a different order and the values must follow their names.
    reversed_labels = list(reversed(L.LABELS))
    loaded_reversed = load_thresholds(path, reversed_labels)
    assert loaded_reversed == pytest.approx(list(reversed(result["thresholds"])))


def test_missing_threshold_file_falls_back_to_half(tmp_path):
    assert load_thresholds(tmp_path / "nope.json") == [0.5] * L.NUM_LABELS


# ---------------------------------------------------------------------------
# ROI
# ---------------------------------------------------------------------------


def test_roi_saving_scales_with_volume_and_rate():
    base = compute_roi(ROIAssumptions())
    more_contracts = compute_roi(ROIAssumptions(contracts_per_year=1000))
    higher_rate = compute_roi(ROIAssumptions(blended_lawyer_hourly_cost=700))
    assert more_contracts.gross_annual_saving > base.gross_annual_saving
    assert higher_rate.gross_annual_saving > base.gross_annual_saving


def test_roi_is_discounted_by_recall():
    """A model that misses half the clauses cannot claim the full time saving."""
    good = compute_roi(ROIAssumptions(model_recall=0.9))
    poor = compute_roi(ROIAssumptions(model_recall=0.45))
    assert poor.gross_annual_saving < good.gross_annual_saving


def test_roi_shrinks_as_the_flag_rate_rises():
    """Flag everything and there is nothing left to skip."""
    selective = compute_roi(ROIAssumptions(flag_rate=0.1))
    indiscriminate = compute_roi(ROIAssumptions(flag_rate=0.9))
    assert indiscriminate.minutes_saved_per_contract < selective.minutes_saved_per_contract


def test_roi_can_be_negative_at_low_volume():
    result = compute_roi(
        ROIAssumptions(contracts_per_year=5, engineering_setup_hours=200)
    )
    assert result.net_annual_saving < 0, "the model must be able to say 'not worth it'"


def test_sensitivity_table_covers_the_grid():
    rows = sensitivity_table(rates=(100.0, 200.0), volumes=(10, 20, 30))
    assert len(rows) == 6
    assert {r["hourly_rate"] for r in rows} == {100.0, 200.0}


# ---------------------------------------------------------------------------
# Model plumbing (no downloads, no GPU)
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch", reason="torch not installed")


def test_lora_target_modules_are_detected_for_distilbert():
    from tiny_model import build_tiny_model

    from contract_risk.modeling import resolve_modules_to_save, resolve_target_modules

    model = build_tiny_model(300, L.NUM_LABELS)
    assert resolve_target_modules(model) == ["q_lin", "v_lin"]
    assert "classifier" in resolve_modules_to_save(model)


def test_lora_target_modules_are_detected_for_bert_style_models():
    from transformers import AutoModelForSequenceClassification, BertConfig

    from contract_risk.modeling import resolve_target_modules

    model = AutoModelForSequenceClassification.from_config(
        BertConfig(
            vocab_size=300, hidden_size=32, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=64, num_labels=L.NUM_LABELS,
        )
    )
    assert resolve_target_modules(model) == ["query", "value"]


def test_lora_freezes_almost_everything():
    from tiny_model import build_tiny_model

    from contract_risk.modeling import ModelConfig, attach_lora, count_parameters

    model = attach_lora(build_tiny_model(300, L.NUM_LABELS), ModelConfig())
    trainable, total = count_parameters(model)
    assert 0 < trainable < total
    assert any(p.requires_grad for n, p in model.named_parameters() if "lora" in n)


def test_training_arguments_drop_removed_names_instead_of_crashing(tmp_path):
    """The whole point of the version-tolerant builder."""
    from contract_risk.modeling import build_training_arguments

    args = build_training_arguments(
        output_dir=str(tmp_path),
        learning_rate=1e-3,
        evaluation_strategy="steps",  # renamed in v5
        eval_steps=10,
        save_strategy="steps",
        save_steps=10,
        this_argument_never_existed=123,  # dropped with a warning
        report_to="none",
    )
    assert args.learning_rate == 1e-3
    assert not hasattr(args, "this_argument_never_existed")


def test_pos_weights_are_higher_for_rarer_labels_and_clipped():
    from contract_risk.train import compute_pos_weights

    df = pd.DataFrame({name: [0] * 100 for name in L.LABELS})
    df.loc[:49, L.LABELS[0]] = 1  # 50% positive
    df.loc[:0, L.LABELS[1]] = 1  # 1% positive
    weights = compute_pos_weights(df, max_weight=20.0)
    assert weights[1] > weights[0]
    assert weights.max() <= 20.0
    assert weights.min() >= 1.0


def test_document_risk_score_is_bounded_and_severity_weighted():
    from contract_risk.inference import document_risk_score

    assert document_risk_score({}) == 0.0
    low = document_risk_score({"Governing Law": 3})
    high = document_risk_score({"Uncapped Liability": 1})
    assert high > low
    everything = document_risk_score({name: 5 for name in L.LABELS})
    assert everything <= 100.0


def test_analyzer_runs_end_to_end_on_a_tiny_model(tmp_path):
    """Proves the inference path works: segment -> batch -> threshold -> report."""
    from tiny_model import build_tiny_model, build_tiny_tokenizer

    from contract_risk.inference import ContractRiskAnalyzer

    tokenizer = build_tiny_tokenizer(
        [CLAUSE_CAP, CLAUSE_RENEWAL, CLAUSE_BORING] * 5, tmp_path / "tok", vocab_size=300
    )
    model = build_tiny_model(tokenizer.vocab_size, L.NUM_LABELS)
    analyzer = ContractRiskAnalyzer(
        model=model, tokenizer=tokenizer, thresholds=[0.0] * L.NUM_LABELS, max_length=128
    )
    text = "\n\n".join([CLAUSE_CAP, CLAUSE_RENEWAL, CLAUSE_BORING])
    report = analyzer.analyze(text)
    assert report.n_clauses > 0
    # Thresholds of 0.0 flag everything, so every clause must come back.
    assert len(report.findings) == report.n_clauses
    assert report.minutes_saved >= 0
    payload = report.to_dict()
    assert "summary" in payload and payload["findings"]


def test_analyzer_handles_empty_input():
    from tiny_model import build_tiny_model

    from contract_risk.inference import ContractRiskAnalyzer

    class DummyTokenizer:
        def __call__(self, *args, **kwargs):
            raise AssertionError("should not be called for empty input")

    analyzer = ContractRiskAnalyzer(
        model=build_tiny_model(300, L.NUM_LABELS),
        tokenizer=DummyTokenizer(),
        thresholds=[0.5] * L.NUM_LABELS,
    )
    report = analyzer.analyze("   ")
    assert report.n_clauses == 0
    assert report.findings == []
