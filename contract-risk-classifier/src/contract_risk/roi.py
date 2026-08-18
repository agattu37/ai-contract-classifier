"""The business case, with every assumption on the surface.

An ROI number is only worth stating if a stakeholder can argue with it. So this
module does three things a single hard-coded calculation does not:

  * names every input and its source;
  * derives the time saving from *measured* pipeline behaviour (what share of
    clauses the model flags) rather than a wish;
  * runs a sensitivity analysis, because the honest answer to "how much does this
    save?" is a range, and saying so is what makes the rest of the number
    credible.

Interview framing: "the point of the ROI model is not the number, it's that every
input is visible and challengeable. If a stakeholder disagrees with the $350 rate,
they change one field and see the answer move."
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ROIAssumptions:
    """Every input to the business case, with a stated basis.

    The rates and volumes are industry-typical ranges, not measurements from a
    specific company - which is exactly how they are labelled in the README. The
    two model-derived numbers (flag rate, recall) come from your own evaluation
    run.
    """

    contracts_per_year: int = 500
    minutes_manual_risk_scan: float = 90.0
    blended_lawyer_hourly_cost: float = 350.0
    clauses_per_contract: float = 82.0  # measured: 41,892 chunks / 510 contracts
    flag_rate: float = 0.18  # share of clauses the model flags, from evaluation
    # A reviewer still skims the unflagged text, so the saving is never 100%.
    # This is the fraction of *unflagged* reading time that genuinely disappears.
    skim_efficiency: float = 0.6
    model_recall: float = 0.80  # macro recall from evaluation
    # Cost of the residual risk: what a missed clause costs on average, times how
    # often the model misses one. Included so the case is not one-sided.
    cost_per_missed_clause: float = 0.0
    engineering_setup_hours: float = 40.0
    engineering_hourly_cost: float = 75.0
    monthly_hosting_cost: float = 0.0  # a LoRA adapter on CPU is essentially free

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ROIResult:
    minutes_saved_per_contract: float
    hours_saved_per_year: float
    gross_annual_saving: float
    annual_cost: float
    net_annual_saving: float
    payback_months: float | None
    assumptions: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_roi(assumptions: ROIAssumptions | None = None) -> ROIResult:
    """Work the saving through step by step, so each line can be challenged."""
    a = assumptions or ROIAssumptions()

    # 1. Of the manual risk scan, the part spent reading clauses that turn out to
    #    be irrelevant is the part triage can compress.
    unflagged_share = max(0.0, 1.0 - a.flag_rate)
    minutes_saved = a.minutes_manual_risk_scan * unflagged_share * a.skim_efficiency

    # 2. Recall discounts the saving: clauses the model misses still have to be
    #    found the slow way, so a reviewer cannot fully trust the shortlist.
    minutes_saved *= a.model_recall

    hours_per_year = a.contracts_per_year * minutes_saved / 60.0
    gross = hours_per_year * a.blended_lawyer_hourly_cost

    setup = a.engineering_setup_hours * a.engineering_hourly_cost
    annual_cost = setup + a.monthly_hosting_cost * 12
    residual = (
        a.contracts_per_year
        * a.clauses_per_contract
        * a.flag_rate
        * (1 - a.model_recall)
        * a.cost_per_missed_clause
    )
    annual_cost += residual
    net = gross - annual_cost

    payback = None
    if gross > 0:
        payback = 12.0 * annual_cost / gross

    return ROIResult(
        minutes_saved_per_contract=minutes_saved,
        hours_saved_per_year=hours_per_year,
        gross_annual_saving=gross,
        annual_cost=annual_cost,
        net_annual_saving=net,
        payback_months=payback,
        assumptions=a.to_dict(),
    )


def sensitivity_table(
    base: ROIAssumptions | None = None,
    rates: tuple[float, ...] = (150.0, 250.0, 350.0, 500.0),
    volumes: tuple[int, ...] = (100, 500, 1000, 5000),
) -> list[dict[str, Any]]:
    """Net annual saving across plausible rate x volume combinations."""
    base = base or ROIAssumptions()
    rows = []
    for rate in rates:
        for volume in volumes:
            a = ROIAssumptions(**{**base.to_dict(), "blended_lawyer_hourly_cost": rate, "contracts_per_year": volume})
            result = compute_roi(a)
            rows.append(
                {
                    "hourly_rate": rate,
                    "contracts_per_year": volume,
                    "hours_saved_per_year": round(result.hours_saved_per_year, 1),
                    "net_annual_saving": round(result.net_annual_saving, 0),
                }
            )
    return rows


def roi_markdown(result: ROIResult, sensitivity: list[dict[str, Any]] | None = None) -> str:
    a = result.assumptions
    lines = [
        "## Business case",
        "",
        "Every figure below is an assumption you can change, not a measurement of "
        "a real company. The model-derived inputs (flag rate, recall) come from "
        "the evaluation run in `results/`.",
        "",
        "| Input | Value | Basis |",
        "|---|---|---|",
        f"| Contracts reviewed per year | {a['contracts_per_year']:,} | mid-size company, assumed |",
        f"| Manual risk-scan time per contract | {a['minutes_manual_risk_scan']:.0f} min | industry-typical for a 20-40 page commercial contract |",
        f"| Blended lawyer cost | ${a['blended_lawyer_hourly_cost']:,.0f}/hr | blended in-house and outside counsel, assumed |",
        f"| Share of clauses flagged | {a['flag_rate']:.0%} | measured on the test split |",
        f"| Model recall (macro) | {a['model_recall']:.0%} | measured on the test split |",
        f"| Skim efficiency on unflagged text | {a['skim_efficiency']:.0%} | assumed; a reviewer still skims |",
        f"| One-off engineering cost | ${a['engineering_setup_hours'] * a['engineering_hourly_cost']:,.0f} | {a['engineering_setup_hours']:.0f} hrs at ${a['engineering_hourly_cost']:,.0f}/hr |",
        "",
        "| Output | Value |",
        "|---|---|",
        f"| Minutes saved per contract | {result.minutes_saved_per_contract:.0f} |",
        f"| Hours saved per year | {result.hours_saved_per_year:,.0f} |",
        f"| Gross annual saving | ${result.gross_annual_saving:,.0f} |",
        f"| Cost (year one) | ${result.annual_cost:,.0f} |",
        f"| **Net saving, year one** | **${result.net_annual_saving:,.0f}** |",
    ]
    if result.payback_months is not None:
        lines.append(f"| Payback period | {result.payback_months:.1f} months |")

    if sensitivity:
        lines += [
            "",
            "### Sensitivity",
            "",
            "| Hourly rate | Contracts/year | Hours saved | Net saving |",
            "|---|---|---|---|",
        ]
        for row in sensitivity:
            lines.append(
                f"| ${row['hourly_rate']:,.0f} | {row['contracts_per_year']:,} | "
                f"{row['hours_saved_per_year']:,.0f} | ${row['net_annual_saving']:,.0f} |"
            )
    return "\n".join(lines)


def save_roi(
    result: ROIResult,
    sensitivity: list[dict[str, Any]] | None = None,
    out_dir: str | Path = "results",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "roi.json").write_text(
        json.dumps({"result": result.to_dict(), "sensitivity": sensitivity or []}, indent=2),
        encoding="utf-8",
    )
    path = out_dir / "roi.md"
    path.write_text(roi_markdown(result, sensitivity) + "\n", encoding="utf-8")
    return path


__all__ = [
    "ROIAssumptions",
    "ROIResult",
    "compute_roi",
    "roi_markdown",
    "save_roi",
    "sensitivity_table",
]
