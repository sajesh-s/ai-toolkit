import math

import pytest

from aikit.costs import (
    ModelPrice,
    budget_runway,
    build_cost,
    cost_per_call,
    format_scenarios,
    monthly_inference_cost,
    scenarios,
)

PRICE = ModelPrice(input_per_1m=3.0, output_per_1m=15.0)


def test_cost_per_call_prices_input_and_output_separately():
    # 1,500 × 3 + 500 × 15 = 4,500 + 7,500 = 12,000 per 1M → 0.012
    assert cost_per_call(1_500, 500, PRICE) == pytest.approx(0.012)


def test_monthly_inference_cost():
    assert monthly_inference_cost(20_000, 1_500, 500, PRICE) == pytest.approx(240.0)


def test_zero_calls_costs_nothing():
    assert monthly_inference_cost(0, 1_500, 500, PRICE) == 0


def test_build_cost_includes_working_days():
    parts = build_cost(dev_person_months=3, day_rate=600)
    assert parts["labour"] == pytest.approx(3 * 20 * 600)  # 36,000, not 1,800
    assert parts["total"] == pytest.approx(36_000)


def test_build_cost_adds_all_parts():
    parts = build_cost(
        dev_person_months=2,
        day_rate=500,
        working_days_per_month=21,
        documents=10_000,
        embedding_cost_per_doc=0.0002,
        monthly_infra=150,
        months_to_launch=3,
    )
    assert parts == pytest.approx(
        {"labour": 21_000, "embedding": 2.0, "infra": 450, "total": 21_452.0}
    )


def test_scenarios_scale_inference_but_not_fixed_costs():
    rows = scenarios(20_000, 1_500, 500, PRICE, monthly_fixed=100)
    assert [r["multiplier"] for r in rows] == [1, 10, 100]
    assert rows[0]["monthly_total"] == pytest.approx(340)
    assert rows[1]["monthly_total"] == pytest.approx(2_500)
    assert rows[2]["annual_total"] == pytest.approx((24_000 + 100) * 12)


def test_lecture_example_three_cents_per_call():
    # $0.03/call × 1,000 calls/day ≈ $900/month: a $10k budget lasts about 11 months
    monthly = 0.03 * 1_000 * 30
    runway = budget_runway(10_000, monthly)
    assert runway["months"] == pytest.approx(11.11, rel=1e-3)


def test_budget_runway_in_weeks():
    runway = budget_runway(budget=12_000, monthly_spend=6_000)
    assert runway["months"] == pytest.approx(2)
    assert runway["weeks"] == pytest.approx(2 * 365.25 / 12 / 7)


def test_budget_runway_zero_spend_is_infinite():
    assert math.isinf(budget_runway(1_000, 0)["weeks"])


@pytest.mark.parametrize(
    "call",
    [
        lambda: ModelPrice(-1, 2),
        lambda: cost_per_call(-5, 10, PRICE),
        lambda: monthly_inference_cost(-1, 10, 10, PRICE),
        lambda: build_cost(dev_person_months=1, day_rate=-100),
        lambda: budget_runway(-1, 10),
        lambda: scenarios(100, 10, 10, PRICE, multipliers=(1, -10)),
    ],
)
def test_negative_inputs_raise_clear_error(call):
    with pytest.raises(ValueError, match="must be zero or more"):
        call()


def test_format_scenarios_has_one_row_per_scenario():
    table = format_scenarios(scenarios(20_000, 1_500, 500, PRICE))
    lines = table.splitlines()
    assert len(lines) == 2 + 3
    assert "100×" in lines[-1]
    assert "€" in lines[-1]


def test_cost_example_runs(capsys):
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "cost_estimate.py"))
    out = capsys.readouterr().out
    assert "Build cost" in out and "100×" in out
