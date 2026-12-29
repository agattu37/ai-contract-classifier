"""Local Gradio review demo using the frozen 96-word SVM."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from functools import lru_cache

# Make `src/` importable whether this runs from the repo root or from app/.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(ROOT / "app"))
from svm_demo import WindowSVM  # noqa: E402
from contract_risk.labels import BY_NAME, LABELS  # noqa: E402

SAMPLE_PATH = ROOT / "data" / "sample_contract.txt"

SEVERITY_ICON = {"high": "🔴", "medium": "🟠", "low": "🟡"}

DISCLAIMER = (
    "**This is a triage tool, not legal advice.** It shortlists clauses for a "
    "human reviewer. A missed clause is always possible, so it must not be the "
    "only thing standing between a company and a signature."
)

@lru_cache(maxsize=1)
def get_analyzer():
    return WindowSVM()


def analyze(contract_text: str):
    text = (contract_text or "").strip()
    if not text or len(text) > 500_000:
        return "Enter between 1 and 500,000 characters.", [], {}

    chunks, margins = get_analyzer().analyze(text)
    rows = []
    counts = {}
    for index, (chunk, scores) in enumerate(zip(chunks, margins), 1):
        flags = [name for name, score in zip(LABELS, scores) if score > -0.2]
        if not flags:
            continue
        for name in flags:
            counts[name] = counts.get(name, 0) + 1
        severity = next(level for level in SEVERITY_ICON
                        if any(BY_NAME[name].severity == level for name in flags))
        rows.append([index, SEVERITY_ICON[severity] + " " + severity,
                     ", ".join(flags), f"{scores.max():.3f}", chunk])

    summary = [f"### Flagged {len(rows)} of {len(chunks)} clauses", ""]
    for name, count in counts.items():
        summary.append(f"- **{name}** ({count}) — {BY_NAME[name].business_question}")
    return "\n".join(summary + ["", DISCLAIMER]), rows, counts


def load_sample() -> str:
    if SAMPLE_PATH.exists():
        return SAMPLE_PATH.read_text(encoding="utf-8")
    return "No sample contract found at data/sample_contract.txt"


def build_demo():
    import gradio as gr
    # No constructor arguments: Gradio 6 removed theme/css/js/head from Blocks.
    with gr.Blocks() as demo:
        gr.Markdown(
            "# AI Contract Risk Classifier\n"
            "Paste a commercial contract. A linear SVM with 96-word windows reads it "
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
            headers=["Clause", "Severity", "Risk flags", "Top margin", "Text"],
            label="Flagged clauses, in document order",
            wrap=True,
        )

        gr.Markdown(
            "#### How to read this\n"
            "- **Top margin** shows the highest SVM score. It is not a probability.\n"
            "- Scores above −0.2 are flagged. Severity comes from the category.\n"
            "- The model compares each full clause with overlapping 96-word passages.\n"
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
    demo.launch(share=os.environ.get("GRADIO_SHARE") == "1")
