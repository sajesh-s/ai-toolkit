"""Estimate the cost of an AI support-ticket assistant at 1×, 10× and 100× usage.

Prices below are illustrative; look up current prices before quoting a client.
Run: python examples/cost_estimate.py
"""

from aikit.costs import ModelPrice, budget_runway, build_cost, format_scenarios, scenarios

price = ModelPrice(input_per_1m=3.0, output_per_1m=15.0)  # illustrative, per 1M tokens

build = build_cost(
    dev_person_months=2,
    day_rate=600,
    documents=5_000,                # help-centre articles for RAG
    embedding_cost_per_doc=0.0002,
    monthly_infra=100,
    months_to_launch=2,
)
print("Build cost:", {k: round(v, 2) for k, v in build.items()})

rows = scenarios(
    calls_per_month=30_000,         # ~1,000 tickets/day
    prompt_tokens=1_500,
    completion_tokens=300,
    price=price,
    monthly_fixed=150,              # monitoring + vector DB plan
)
print()
print(format_scenarios(rows))

annual_budget = 15_000
for row in rows:
    weeks = budget_runway(annual_budget, row["monthly_total"])["weeks"]
    print(f"At {row['multiplier']:g}× usage a €{annual_budget:,} run budget lasts {weeks:,.1f} weeks")
