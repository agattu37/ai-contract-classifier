"""Gradio demo: paste a contract, get a risk-flagged breakdown.

Two compatibility notes, because this is where a demo silently dies six months
after you build it:

* Gradio 6 moved `theme`, `css`, `js` and `head` off the `gr.Blocks(...)`
  constructor and onto `launch()`. Passing `theme=` to `Blocks` raises a
  TypeError on v6. This file passes nothing to the constructor, so it runs on
  v5 and v6 alike.
* The app never does its own clause splitting. It calls the same
  `segment_contract` the training data was built with, via
  `ContractRiskAnalyzer`. If the demo and the training set disagree about what a
  clause is, the metrics in your README stop describing the demo.

Run locally:   python app/app.py
On Spaces:     this file at the repo root as app.py, with requirements.txt
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import gradio as gr

# Make `src/` importable whether this runs from the repo root or from app/.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from contract_risk.inference import ContractRiskAnalyzer  # noqa: E402
from contract_risk.labels import BY_NAME, LABELS  # noqa: E402

ADAPTER_DIR = os.environ.get("ADAPTER_DIR", str(ROOT / "models" / "lora-adapter"))
THRESHOLDS_PATH = os.environ.get("THRESHOLDS_PATH", str(ROOT / "results" / "thresholds.json"))
SAMPLE_PATH = ROOT / "data" / "sample_contract.txt"

SEVERITY_ICON = {"high": "🔴", "medium": "🟠", "low": "🟡"}

DISCLAIMER = (
    "**This is a triage tool, not legal advice.** It shortlists clauses for a "
    "human reviewer. A missed clause is always possible, so it must not be the "
    "only thing standing between a company and a signature."
)

_analyzer: ContractRiskAnalyzer | None = None
_load_error: str | None = None


def get_analyzer() -> ContractRiskAnalyzer | None:
    """Load the model once, lazily, and remember any failure.

    Lazy because Spaces boots the UI before anyone clicks anything, and a
    2-second model load at import time is 2 seconds of a blank page.
    """
    global _analyzer, _load_error
    if _analyzer is not None or _load_error is not None:
        return _analyzer
    try:
        _analyzer = ContractRiskAnalyzer.from_pretrained(
            ADAPTER_DIR,
            thresholds_path=THRESHOLDS_PATH if Path(THRESHOLDS_PATH).exists() else None,
        )
    except Exception as exc:  # pragma: no cover - depends on artifacts present
        _load_error = (
            f"Could not load the adapter from `{ADAPTER_DIR}`.\n\n`{exc}`\n\n"
            "Train one first: `python -m contract_risk.cli train`"
        )
    return _analyzer


def analyze(contract_text: str):
    """Returns (summary markdown, findings table, per-category counts)."""
    analyzer = get_analyzer()
    if analyzer is None:
        return _load_error or "Model unavailable.", [], {}

    text = (contract_text or "").strip()
    if len(text) < 100:
        return (
            "Paste at least a paragraph or two of contract text - the model works "
            "on clause-sized chunks, so a single line has nothing to segment.",
            [],
            {},
        )

    report = analyzer.analyze(text, max_clauses=400)
    if not report.findings:
        return (
            f"Scanned {report.n_clauses} clauses and flagged none of the 10 risk "
            "categories. That is a real answer, but treat it as *nothing found*, "
            "not *nothing there* - recall is not 100%.",
            [],
            {},
        )

    rows = []
    for finding in report.findings:
        top = max(finding.probabilities.items(), key=lambda kv: kv[1])
        rows.append(
            [
                finding.clause_index,
                f"{SEVERITY_ICON.get(finding.max_severity, '')} {finding.max_severity}",
                ", ".join(finding.flags),
                f"{top[1]:.0%}",
                finding.text[:300] + ("..." if len(finding.text) > 300 else ""),
            ]
        )

    summary_lines = [
        f"### {report.summary_text()}",
        "",
        "| Risk category | Clauses flagged | Severity | Why a reviewer cares |",
        "|---|---|---|---|",
    ]
    for name, count in sorted(report.category_counts.items(), key=lambda kv: -kv[1]):
        category = BY_NAME.get(name)
        summary_lines.append(
            f"| {name} | {count} | {category.severity if category else '-'} | "
            f"{category.business_question if category else ''} |"
        )
    summary_lines += ["", DISCLAIMER]

    return "\n".join(summary_lines), rows, report.category_counts


def load_sample() -> str:
    if SAMPLE_PATH.exists():
        return SAMPLE_PATH.read_text(encoding="utf-8")
    return "No sample contract found at data/sample_contract.txt"


def build_demo() -> gr.Blocks:
    # No constructor arguments: Gradio 6 removed theme/css/js/head from Blocks.
    with gr.Blocks() as demo:
        gr.Markdown(
            "# AI Contract Risk Classifier\n"
            "Paste a commercial contract. A LoRA fine-tuned DistilBERT reads it "
            "clause by clause and flags the ones that fall into "
            f"**{len(LABELS)} risk categories** a reviewer would hunt for by hand.\n\n"
            "Built on CUAD (The Atticus Project, CC BY 4.0). "
            + DISCLAIMER
        )
        with gr.Row():
            with gr.Column(scale=3):
                contract_input = gr.Textbox(
                    lines=18,
                    label="Contract text",
                    placeholder="Paste contract text here...",
                )
                with gr.Row():
                    analyze_button = gr.Button("Analyse contract", variant="primary")
                    sample_button = gr.Button("Load sample contract")
            with gr.Column(scale=2):
                summary_output = gr.Markdown(label="Summary")
                counts_output = gr.JSON(label="Flags per category")

        findings_output = gr.Dataframe(
            headers=["Clause", "Severity", "Risk flags", "Confidence", "Text"],
            label="Flagged clauses, in document order",
            wrap=True,
        )

        gr.Markdown(
            "#### How to read this\n"
            "- **Confidence** is the model's probability for its strongest flag, "
            "not a probability that the clause is dangerous.\n"
            "- Thresholds differ per category on purpose: high-severity categories "
            "are tuned to favour recall, so expect a few extra false positives "
            "there. That trade is deliberate - a wasted minute beats a missed "
            "liability clause.\n"
            "- Nothing flagged is not proof of nothing present."
        )

        analyze_button.click(
            fn=analyze,
            inputs=[contract_input],
            outputs=[summary_output, findings_output, counts_output],
        )
        sample_button.click(fn=load_sample, inputs=None, outputs=[contract_input])
    return demo


if __name__ == "__main__":
    demo = build_demo()
    # share=True gives a temporary public URL from Colab. For a permanent link,
    # push this repo to a Hugging Face Space.
    demo.launch(share=bool(os.environ.get("GRADIO_SHARE")))
