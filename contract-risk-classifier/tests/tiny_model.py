"""Build a tiny tokenizer + model locally, with no network access.

Why this exists: the training path (weighted BCE loss, PEFT wrapping, the
Trainer's argument names, label dtypes) is exactly where version drift bites, and
you should not need a GPU or a model download to find out it is broken. These
helpers let the test suite run the real `build_trainer` / `train` code on a
2-layer random-weight model in a few seconds on CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable


def build_tiny_tokenizer(texts: Iterable[str], out_dir: str | Path, vocab_size: int = 3000):
    """Train a small WordPiece tokenizer from scratch and load it via transformers."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.Sequence([normalizers.NFD(), normalizers.Lowercase(), normalizers.StripAccents()])
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece()
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tok.train_from_iterator(
        texts,
        trainer=trainers.WordPieceTrainer(vocab_size=vocab_size, special_tokens=specials),
    )
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
    )
    path = out_dir / "tokenizer.json"
    tok.save(str(path))

    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(path),
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    fast.save_pretrained(out_dir)
    return fast


def build_tiny_model(vocab_size: int, num_labels: int, id2label=None, label2id=None):
    """A 2-layer DistilBERT with random weights - same architecture, tiny cost."""
    from transformers import AutoModelForSequenceClassification, DistilBertConfig

    config = DistilBertConfig(
        vocab_size=vocab_size,
        dim=64,
        n_layers=2,
        n_heads=4,
        hidden_dim=128,
        max_position_embeddings=512,
        num_labels=num_labels,
        problem_type="multi_label_classification",
        id2label=id2label,
        label2id=label2id,
    )
    return AutoModelForSequenceClassification.from_config(config)
