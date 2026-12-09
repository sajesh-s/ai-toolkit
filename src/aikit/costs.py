"""Cost estimation for Gen AI projects.

Plain arithmetic, no API calls, so estimates are reproducible and testable.
Prices are always passed in: model prices change, so never hard-code them.

Source: Ironhack Week 2, Day 3 — project management for AI projects.
Runbook: 02-solution-design/cost-estimation.md
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

TOKENS_PER_PRICE_UNIT = 1_000_000  # providers quote prices per 1M tokens
DAYS_PER_WEEK = 7
AVG_DAYS_PER_MONTH = 365.25 / 12


def _check_non_negative(**values: float) -> None:
    for name, value in values.items():
        if value is None or value < 0:
            raise ValueError(
                f"{name} must be zero or more, got {value!r}. "
                "Check the input; costs and volumes can't be negative."
            )


@dataclass(frozen=True)
class ModelPrice:
    """Price of one model, per 1M tokens, in any currency (keep it consistent)."""

    input_per_1m: float
    output_per_1m: float

    def __post_init__(self) -> None:
        _check_non_negative(input_per_1m=self.input_per_1m, output_per_1m=self.output_per_1m)


def cost_per_call(prompt_tokens: float, completion_tokens: float, price: ModelPrice) -> float:
    """Cost of one call. Input and output tokens are priced separately."""
    _check_non_negative(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return (
        prompt_tokens * price.input_per_1m + completion_tokens * price.output_per_1m
    ) / TOKENS_PER_PRICE_UNIT


def monthly_inference_cost(
    calls_per_month: float,
    prompt_tokens: float,
    completion_tokens: float,
    price: ModelPrice,
) -> float:
    """(prompt tokens × input price + completion tokens × output price) × calls per month."""
    _check_non_negative(calls_per_month=calls_per_month)
    return calls_per_month * cost_per_call(prompt_tokens, completion_tokens, price)


def build_cost(
    dev_person_months: float,
    day_rate: float,
    working_days_per_month: float = 20,
    documents: float = 0,
    embedding_cost_per_doc: float = 0.0,
    monthly_infra: float = 0.0,
    months_to_launch: float = 0,
) -> dict[str, float]:
    """One-off cost to get to launch, split into parts.

    labour    = person-months × working days per month × day rate
                (the lecture's formula omits working days; without it labour is ~20× too low)
    embedding = documents × embedding cost per document
    infra     = monthly infra × months to launch
    """
    _check_non_negative(
        dev_person_months=dev_person_months,
        day_rate=day_rate,
        working_days_per_month=working_days_per_month,
        documents=documents,
        embedding_cost_per_doc=embedding_cost_per_doc,
        monthly_infra=monthly_infra,
        months_to_launch=months_to_launch,
    )
    parts = {
        "labour": dev_person_months * working_days_per_month * day_rate,
        "embedding": documents * embedding_cost_per_doc,
        "infra": monthly_infra * months_to_launch,
    }
    parts["total"] = sum(parts.values())
    return parts


def scenarios(
    calls_per_month: float,
    prompt_tokens: float,
    completion_tokens: float,
    price: ModelPrice,
    monthly_fixed: float = 0.0,
    multipliers: Iterable[float] = (1, 10, 100),
) -> list[dict[str, float]]:
    """Monthly and annual run cost at several usage levels (default 1×, 10×, 100×).

    monthly_fixed covers costs that don't grow with usage (licences, reserved
    instances, monitoring tools). Agree with the client which row the budget covers.
    """
    _check_non_negative(monthly_fixed=monthly_fixed)
    rows = []
    for m in multipliers:
        _check_non_negative(multiplier=m)
        calls = calls_per_month * m
        inference = monthly_inference_cost(calls, prompt_tokens, completion_tokens, price)
        monthly = inference + monthly_fixed
        rows.append(
            {
                "multiplier": m,
                "calls_per_month": calls,
                "monthly_inference": inference,
                "monthly_total": monthly,
                "annual_total": monthly * 12,
            }
        )
    return rows


def budget_runway(budget: float, monthly_spend: float) -> dict[str, float]:
    """How long a budget lasts at a given monthly spend.

    Use it to set alerts: "at this rate the annual budget runs out in N weeks".
    Returns infinite values when spend is zero.
    """
    _check_non_negative(budget=budget, monthly_spend=monthly_spend)
    if monthly_spend == 0:
        return {"months": float("inf"), "weeks": float("inf"), "days": float("inf")}
    months = budget / monthly_spend
    days = months * AVG_DAYS_PER_MONTH
    return {"months": months, "weeks": days / DAYS_PER_WEEK, "days": days}


def format_scenarios(rows: list[dict[str, float]], currency: str = "€") -> str:
    """Plain-text table of scenarios() output, for proposals and logs."""
    header = f"{'usage':>6} | {'calls/month':>12} | {'monthly':>12} | {'annual':>14}"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['multiplier']:>5g}× | {r['calls_per_month']:>12,.0f} | "
            f"{currency}{r['monthly_total']:>11,.2f} | {currency}{r['annual_total']:>13,.2f}"
        )
    return "\n".join(lines)
