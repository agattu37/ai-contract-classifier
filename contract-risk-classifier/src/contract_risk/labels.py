"""Risk taxonomy: how CUAD's 41 research categories become 10 business risk labels.

Design decision worth defending in an interview
-----------------------------------------------
CUAD labels 41 clause categories chosen by lawyers for *due-diligence* purposes.
Many of them are metadata (Document Name, Parties, Agreement Date) rather than
risk. Others are near-duplicates of each other from a commercial-risk point of
view (Renewal Term and Notice Period To Terminate Renewal are two halves of the
same auto-renewal trap).

So we do not train on 41 labels. We define 10 *business* risk categories and map
CUAD categories into them. Every label below is grounded in real CUAD
annotations - nothing is invented, and nothing is a category CUAD cannot support.

Note on "Indemnification": it is NOT a CUAD category. Earlier drafts of this
project listed it; training a label with no ground truth would silently produce a
column of zeros and a meaningless F1. Covenant Not To Sue, Insurance and
Liquidated Damages are the risk-allocation categories CUAD actually annotates,
so those are what we use.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# The 41 CUAD categories, exactly as they appear in CUADv1.json question ids.
# Order matters only for reporting.
# ---------------------------------------------------------------------------
CUAD_CATEGORIES: tuple[str, ...] = (
    "Document Name",
    "Parties",
    "Agreement Date",
    "Effective Date",
    "Expiration Date",
    "Renewal Term",
    "Notice Period To Terminate Renewal",
    "Governing Law",
    "Most Favored Nation",
    "Non-Compete",
    "Exclusivity",
    "No-Solicit Of Customers",
    "Competitive Restriction Exception",
    "No-Solicit Of Employees",
    "Non-Disparagement",
    "Termination For Convenience",
    "Rofr/Rofo/Rofn",
    "Change Of Control",
    "Anti-Assignment",
    "Revenue/Profit Sharing",
    "Price Restrictions",
    "Minimum Commitment",
    "Volume Restriction",
    "Ip Ownership Assignment",
    "Joint Ip Ownership",
    "License Grant",
    "Non-Transferable License",
    "Affiliate License-Licensor",
    "Affiliate License-Licensee",
    "Unlimited/All-You-Can-Eat-License",
    "Irrevocable Or Perpetual License",
    "Source Code Escrow",
    "Post-Termination Services",
    "Audit Rights",
    "Uncapped Liability",
    "Cap On Liability",
    "Liquidated Damages",
    "Warranty Duration",
    "Insurance",
    "Covenant Not To Sue",
    "Third Party Beneficiary",
)


@dataclass(frozen=True)
class RiskCategory:
    """One business risk label the model predicts."""

    name: str
    cuad_categories: tuple[str, ...]
    severity: str  # "high" | "medium" | "low" - drives thresholds and risk score
    business_question: str  # what a reviewer is actually asking
    why_it_matters: str

    @property
    def fn_cost(self) -> float:
        """Relative cost of a *missed* clause (false negative).

        Used two ways: to pick the F-beta used for per-category threshold tuning,
        and to weight the document-level risk score. These are deliberately
        round, documented numbers, not measured ones - see docs/ASSUMPTIONS.md.
        """
        return {"high": 5.0, "medium": 2.0, "low": 1.0}[self.severity]

    @property
    def fbeta(self) -> float:
        """beta > 1 weights recall above precision, for clauses we cannot miss."""
        return {"high": 2.0, "medium": 1.5, "low": 1.0}[self.severity]


RISK_CATEGORIES: tuple[RiskCategory, ...] = (
    RiskCategory(
        name="Uncapped Liability",
        cuad_categories=("Uncapped Liability",),
        severity="high",
        business_question="Can our losses under this contract exceed any ceiling?",
        why_it_matters=(
            "The single most expensive clause type to miss. An uncapped indemnity or "
            "liability carve-out can exceed the contract value by orders of magnitude."
        ),
    ),
    RiskCategory(
        name="Liability Cap",
        cuad_categories=("Cap On Liability",),
        severity="high",
        business_question="Is there a ceiling on liability, and how big is it?",
        why_it_matters=(
            "The counterpart to the above. Reviewers need both: the presence of a cap "
            "and the carve-outs that defeat it."
        ),
    ),
    RiskCategory(
        name="Liquidated Damages",
        cuad_categories=("Liquidated Damages",),
        severity="high",
        business_question="Are there pre-agreed penalty payments if we breach?",
        why_it_matters=(
            "Fixed penalties bypass the usual 'prove your losses' step, so exposure is "
            "immediate and quantifiable."
        ),
    ),
    RiskCategory(
        name="Auto-Renewal",
        cuad_categories=("Renewal Term", "Notice Period To Terminate Renewal"),
        severity="high",
        business_question="Does this roll over automatically, and by when must we object?",
        why_it_matters=(
            "The classic silent-money clause: miss the notice window and the company is "
            "locked in for another term. Both CUAD halves describe the same trap."
        ),
    ),
    RiskCategory(
        name="Termination for Convenience",
        cuad_categories=("Termination For Convenience",),
        severity="medium",
        business_question="Can either side walk away without cause?",
        why_it_matters=(
            "Determines whether revenue is contractually secure or cancellable on notice."
        ),
    ),
    RiskCategory(
        name="Change of Control",
        cuad_categories=("Change Of Control",),
        severity="medium",
        business_question="What happens to this contract if we are acquired?",
        why_it_matters=(
            "A deal-blocker in M&A diligence: consent or termination rights on a change "
            "of control can hold up an acquisition."
        ),
    ),
    RiskCategory(
        name="Anti-Assignment",
        cuad_categories=("Anti-Assignment",),
        severity="medium",
        business_question="Do we need their consent to transfer this agreement?",
        why_it_matters="Same diligence use as change of control, different mechanism.",
    ),
    RiskCategory(
        name="Non-Compete / Exclusivity",
        cuad_categories=("Non-Compete", "Exclusivity", "No-Solicit Of Customers"),
        severity="high",
        business_question="Does this restrict who else we can sell to or work with?",
        why_it_matters=(
            "Restrictions on future business are easy to sign and expensive to unwind. "
            "The three CUAD categories are different phrasings of the same commercial "
            "restraint."
        ),
    ),
    RiskCategory(
        name="IP Ownership Transfer",
        cuad_categories=("Ip Ownership Assignment", "Joint Ip Ownership"),
        severity="high",
        business_question="Are we giving away or sharing ownership of what we build?",
        why_it_matters=(
            "For a technology company this can be the most valuable thing in the "
            "document, and it is often buried in a services schedule."
        ),
    ),
    RiskCategory(
        name="Governing Law",
        cuad_categories=("Governing Law",),
        severity="low",
        business_question="Whose law and courts apply?",
        why_it_matters=(
            "Rarely a surprise, always needed. Included partly as a *control label*: "
            "it is frequent and formulaic, so if the model cannot learn this one, "
            "something is wrong with the pipeline rather than with the hard categories."
        ),
    ),
)

LABELS: tuple[str, ...] = tuple(c.name for c in RISK_CATEGORIES)
NUM_LABELS: int = len(LABELS)
LABEL2ID: dict[str, int] = {name: i for i, name in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {i: name for name, i in LABEL2ID.items()}

# CUAD category -> our label (a CUAD category maps to at most one risk label)
CUAD_TO_LABEL: dict[str, str] = {
    cuad: cat.name for cat in RISK_CATEGORIES for cuad in cat.cuad_categories
}

BY_NAME: dict[str, RiskCategory] = {c.name: c for c in RISK_CATEGORIES}


def severity_of(label: str) -> str:
    return BY_NAME[label].severity


def fn_cost_of(label: str) -> float:
    return BY_NAME[label].fn_cost


def validate_taxonomy() -> None:
    """Fail loudly if the taxonomy references a CUAD category that does not exist.

    This runs in the test suite. A typo like 'Cap on Liability' (lower-case 'on')
    would otherwise produce an all-zero label column and a silently broken model.
    """
    unknown = sorted(set(CUAD_TO_LABEL) - set(CUAD_CATEGORIES))
    if unknown:
        raise ValueError(
            f"These mapped categories are not real CUAD categories: {unknown}. "
            "Check spelling and capitalisation against CUAD_CATEGORIES."
        )
    seen: dict[str, str] = {}
    for cat in RISK_CATEGORIES:
        for cuad in cat.cuad_categories:
            if cuad in seen:
                raise ValueError(
                    f"CUAD category {cuad!r} is mapped to both {seen[cuad]!r} and "
                    f"{cat.name!r}; a category may only feed one label."
                )
            seen[cuad] = cat.name


def taxonomy_markdown() -> str:
    """Human-readable mapping table for the README."""
    rows = [
        "| # | Risk label | Severity | CUAD source categories |",
        "|---|---|---|---|",
    ]
    for i, cat in enumerate(RISK_CATEGORIES, 1):
        rows.append(
            f"| {i} | {cat.name} | {cat.severity} | "
            f"{', '.join(cat.cuad_categories)} |"
        )
    return "\n".join(rows)


__all__ = [
    "CUAD_CATEGORIES",
    "RISK_CATEGORIES",
    "RiskCategory",
    "LABELS",
    "NUM_LABELS",
    "LABEL2ID",
    "ID2LABEL",
    "CUAD_TO_LABEL",
    "BY_NAME",
    "severity_of",
    "fn_cost_of",
    "validate_taxonomy",
    "taxonomy_markdown",
]
