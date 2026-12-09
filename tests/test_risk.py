"""Mean-CVaR selection over a strategy ranking (strategy/risk.py).

Synthetic rankings only: the module is pure arithmetic over two columns the engine already
emits, so it is tested on cases where the right answer can be worked out by hand.
"""

import pandas as pd
import pytest

from apexstrategy.strategy.risk import (
    appetite_bands,
    efficient_frontier,
    mean_cvar_choice,
)


def ranking(rows):
    return pd.DataFrame(rows, columns=["label", "delta_s", "cvar10_delta_s"])


# gain = -delta. A: greedy and risky. B: middle. C: safe. D: dominated by B.
CASE = ranking(
    [
        ("A", -4.0, 6.0),
        ("B", -3.0, 2.0),
        ("C", -1.0, 0.5),
        ("D", -2.5, 3.0),
    ]
)


def test_dominated_plan_is_off_the_frontier():
    front = efficient_frontier(CASE)
    assert list(front["label"]) == ["C", "B", "A"]


def test_frontier_reads_safest_to_greediest():
    front = efficient_frontier(CASE)
    assert front["shortfall_s"].is_monotonic_increasing
    assert front["gain_s"].is_monotonic_increasing


def test_zero_appetite_reproduces_the_engine_ranking():
    assert mean_cvar_choice(CASE, 0.0)["label"] == "A"


def test_choice_moves_to_safer_plans_as_aversion_grows():
    # A vs B cross at (4-3)/(6-2) = 0.25; B vs C at (3-1)/(2-0.5) = 1.333...
    assert mean_cvar_choice(CASE, 0.2)["label"] == "A"
    assert mean_cvar_choice(CASE, 0.3)["label"] == "B"
    assert mean_cvar_choice(CASE, 1.5)["label"] == "C"


def test_bands_tile_the_appetite_range_with_hand_computed_breakpoints():
    bands = appetite_bands(CASE, lam_max=2.0)
    assert [b.label for b in bands] == ["A", "B", "C"]
    assert bands[0].lam_from == 0.0
    assert bands[0].lam_to == pytest.approx(0.25)
    assert bands[1].lam_to == pytest.approx(4 / 3)
    assert bands[-1].lam_to == 2.0
    for a, b in zip(bands, bands[1:], strict=False):
        assert a.lam_to == pytest.approx(b.lam_from)


def test_bands_agree_with_pointwise_choice():
    bands = appetite_bands(CASE, lam_max=2.0)
    for b in bands:
        mid = (b.lam_from + b.lam_to) / 2
        assert mean_cvar_choice(CASE, mid)["label"] == b.label


def test_a_dominated_plan_never_wins_at_any_appetite():
    for lam in [0, 0.1, 0.25, 0.5, 1, 1.5, 3, 10]:
        assert mean_cvar_choice(CASE, lam)["label"] != "D"


def test_single_dominant_plan_is_one_band():
    r = ranking([("best", -3.0, 0.1), ("worse", -1.0, 2.0)])
    bands = appetite_bands(r, lam_max=5.0)
    assert [b.label for b in bands] == ["best"]
    assert bands[0].lam_to == 5.0


def test_baseline_row_is_a_legitimate_point():
    # The executed plan sits at the origin (no gain, no switching risk). A risk-averse
    # enough desk should be allowed to keep it.
    r = ranking([("as executed", 0.0, 0.0), ("switch", -2.0, 4.0)])
    assert mean_cvar_choice(r, 0.0)["label"] == "switch"
    assert mean_cvar_choice(r, 1.0)["label"] == "as executed"
    assert [b.label for b in appetite_bands(r, 2.0)] == ["switch", "as executed"]


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        efficient_frontier(pd.DataFrame({"label": ["x"]}))
    with pytest.raises(ValueError):
        mean_cvar_choice(CASE, -0.1)
    with pytest.raises(ValueError):
        appetite_bands(CASE, lam_max=0)
