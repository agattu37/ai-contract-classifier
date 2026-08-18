"""Cut a contract into clause-sized chunks.

Why this module exists at all
-----------------------------
This is the single most important design decision in the project, and the one the
original blueprint left blank.

CUAD gives you a whole contract (median ~33,000 characters) plus character spans
for the clauses lawyers care about. A transformer reads a few hundred tokens. So
something has to cut the contract up. Two tempting shortcuts both break:

1. "Use the whole contract as the text." It gets truncated at 384 tokens, so 99%
   of the document - including nearly every labelled clause - is thrown away, and
   the labels no longer describe the text the model sees.
2. "Use the gold answer spans as the training texts." Then every positive example
   is a perfectly-trimmed clause and every negative is something else entirely.
   The model learns the *shape of the annotation*, scores brilliantly offline, and
   collapses in the demo, where nobody hands it pre-trimmed clauses. That is
   train/serve skew.

So: one segmentation function, used to build the training set *and* used by the
demo at inference time. Same code path, same distribution of inputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Blank line (possibly with stray spaces) - the paragraph separator in CUAD text.
_PARA_BREAK = re.compile(r"\n[ \t]*\n+")
# Sentence-ish boundary: end punctuation followed by whitespace. Contracts also
# use ';' to chain obligations, and section numbers like "(a)" start new clauses.
_SENTENCE_END = re.compile(r"(?<=[.;:!?])\s+")
_WS = re.compile(r"\s+")

DEFAULT_MIN_CHARS = 250
DEFAULT_MAX_CHARS = 1400


@dataclass(frozen=True)
class Chunk:
    """A candidate clause: raw text plus where it came from in the document."""

    text: str
    start: int
    end: int

    @property
    def n_chars(self) -> int:
        return self.end - self.start

    def clean(self) -> str:
        """Model-ready text: collapse the ragged whitespace of scanned contracts.

        Cleaning happens *after* offsets are fixed, so labelling by character
        overlap is never affected by it.
        """
        return normalise_whitespace(self.text)


def normalise_whitespace(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of blank-line-separated paragraphs, offsets preserved."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _PARA_BREAK.finditer(text):
        if match.start() > cursor:
            spans.append((cursor, match.start()))
        cursor = match.end()
    if cursor < len(text):
        spans.append((cursor, len(text)))
    # Drop spans that are only whitespace.
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _split_long_span(
    text: str, start: int, end: int, max_chars: int
) -> list[tuple[int, int]]:
    """Break an oversized paragraph on sentence boundaries, never mid-word."""
    body = text[start:end]
    if len(body) <= max_chars:
        return [(start, end)]

    # Candidate cut points, relative to `start`.
    cuts = [m.start() for m in _SENTENCE_END.finditer(body)]
    pieces: list[tuple[int, int]] = []
    piece_start = 0
    last_cut = 0
    for cut in cuts:
        if cut - piece_start >= max_chars:
            # Prefer the previous sentence boundary; if there wasn't one, hard-cut.
            boundary = last_cut if last_cut > piece_start else cut
            pieces.append((start + piece_start, start + boundary))
            piece_start = boundary
        last_cut = cut
    pieces.append((start + piece_start, end))

    # Anything still oversized (a single enormous sentence, common in contracts)
    # gets a hard character cut so no chunk can blow past max_chars.
    final: list[tuple[int, int]] = []
    for s, e in pieces:
        while e - s > max_chars:
            final.append((s, s + max_chars))
            s += max_chars
        if e > s:
            final.append((s, e))
    return [(s, e) for s, e in final if text[s:e].strip()]


def segment_contract(
    text: str,
    min_chars: int = DEFAULT_MIN_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Chunk]:
    """Split a contract into clause-sized chunks with original character offsets.

    Rules, in order:
      1. Start from blank-line paragraphs - contracts are already written in them.
      2. Any paragraph longer than `max_chars` is split on sentence boundaries.
      3. Consecutive short paragraphs are glued together until they reach
         `min_chars`, because a bare heading like "12. INDEMNITY" carries no
         signal on its own but a lot in front of the paragraph that follows it.

    Offsets are always into the *original* string, so labels derived from CUAD
    character spans line up exactly.
    """
    if not text or not text.strip():
        return []

    units: list[tuple[int, int]] = []
    for start, end in _paragraph_spans(text):
        units.extend(_split_long_span(text, start, end, max_chars))

    chunks: list[Chunk] = []
    buf_start: int | None = None
    buf_end: int | None = None
    for start, end in units:
        if buf_start is None:
            buf_start, buf_end = start, end
        elif (end - buf_start) <= max_chars:
            buf_end = end
        else:
            chunks.append(Chunk(text[buf_start:buf_end], buf_start, buf_end))
            buf_start, buf_end = start, end

        assert buf_start is not None and buf_end is not None
        if (buf_end - buf_start) >= min_chars:
            chunks.append(Chunk(text[buf_start:buf_end], buf_start, buf_end))
            buf_start = buf_end = None

    if buf_start is not None and buf_end is not None:
        chunks.append(Chunk(text[buf_start:buf_end], buf_start, buf_end))

    return [c for c in chunks if c.text.strip()]


def overlap_chars(a: tuple[int, int], b: tuple[int, int]) -> int:
    """How many characters two half-open spans share."""
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


__all__ = [
    "Chunk",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MIN_CHARS",
    "normalise_whitespace",
    "overlap_chars",
    "segment_contract",
]
