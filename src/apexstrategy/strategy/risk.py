"""Risk appetite: choosing among pit plans the way a desk chooses among positions.

The engine ranks on expected race time and reports the downside beside it rather than
folding it in, because "collapsing the two into one number needs a risk preference nobody
has measured" (``engine`` module docstring). This module does not pretend to have measured
one. It takes the preference as an *input* and answers two questions a strategist can only
ask once the two columns sit side by side:

1. **Which plans are worth considering at all?** A plan that is slower on average *and*
   worse in its bad tenth than some other plan is dominated: no risk preference picks it.
   What is left is the efficient frontier of expected gain against expected shortfall.
2. **For which appetites does each frontier plan win?** Scoring a plan as
   ``gain - lambda * shortfall`` (mean minus a penalty on CVaR, the standard mean-risk form)
   makes the choice a function of one number. The score of each plan is a straight line in
   lambda, so the winner over ``[0, lambda_max]`` is the upper envelope of those lines and
   changes only at a handful of breakpoints. Reporting the breakpoints is more honest than
   reporting one pick, because it shows how much appetite it takes to change the call.

Both axes are the engine's own paired columns, so they inherit its guarantees:

* ``gain_s = -delta_s``: expected seconds saved against the baseline, from common random
  draws.
* ``shortfall_s = cvar10_delta_s``: mean of the worst tenth of that same paired difference.
  It is a cost on the *switch*, not on race time, which is why it ranks anything at all.

What this is not: a finance model. Nothing here is fitted, and nothing here is money. It is
the mean-CVaR selection rule borrowed from portfolio choice, applied to simulated race
time, and it is only as good as the simulator's tails, which the validation reports as the
weakest part of the uncertainty model on an unseen season (``docs/uncertainty-architecture``).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

#: Columns read from a ``StrategyRanking.table()`` frame (or the showcase export).
REQUIRED_COLUMNS = ("label", "delta_s", "cvar10_delta_s")

#: Two plans whose gain and shortfall agree to within this many seconds are the same point.
#: Rounded exports carry three decimals; anything finer is noise.
TIE_S = 1e-9


@dataclass(frozen=True)
class AppetiteBand:
    """One stretch of risk appetite over which a single plan is the mean-CVaR choice."""

    label: str
    lam_from: float
    lam_to: float
    gain_s: float
    shortfall_s: float


def _checked(ranking: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in ranking.columns]
    if missing:
        raise ValueError(f"ranking is missing columns: {missing}")
    if ranking.empty:
        raise ValueError("ranking is empty")
    out = ranking.copy()
    out["gain_s"] = -out["delta_s"].astype(float)
    out["shortfall_s"] = out["cvar10_delta_s"].astype(float)
    return out


def efficient_frontier(ranking: pd.DataFrame) -> pd.DataFrame:
    """Plans not dominated on (more expected gain, less expected shortfall).

    A plan is dominated when another plan is at least as good on both axes and strictly
    better on one. Returned sorted by shortfall ascending, so the frontier reads left to
    right from the safest efficient plan to the greediest.
    """
    df = _checked(ranking)
    # Sort by shortfall, then by gain descending: walking left to right, a plan is on the
    # frontier exactly when it gains more than everything safer than it.
    df = df.sort_values(["shortfall_s", "gain_s"], ascending=[True, False])
    keep, best_gain = [], float("-inf")
    for idx, row in df.iterrows():
        if row["gain_s"] > best_gain + TIE_S:
            keep.append(idx)
            best_gain = row["gain_s"]
    return df.loc[keep].reset_index(drop=True)


def mean_cvar_choice(ranking: pd.DataFrame, risk_aversion: float) -> pd.Series:
    """The plan maximising ``gain - risk_aversion * shortfall``.

    ``risk_aversion = 0`` is the engine's own ranking (expected time only). Ties break
    toward the smaller shortfall, then toward the engine's order.
    """
    if risk_aversion < 0:
        raise ValueError("risk_aversion must be >= 0")
    df = _checked(ranking).reset_index(drop=True)
    df["score"] = df["gain_s"] - risk_aversion * df["shortfall_s"]
    df["_order"] = range(len(df))
    best = df.sort_values(["score", "shortfall_s", "_order"], ascending=[False, True, True])
    return best.iloc[0].drop(labels=["_order"])


def appetite_bands(ranking: pd.DataFrame, lam_max: float = 2.0) -> list[AppetiteBand]:
    """Which plan wins for each risk appetite in ``[0, lam_max]``.

    Only frontier plans can ever win (a dominated plan loses to its dominator at every
    lambda), and along the frontier the winner moves monotonically toward lower shortfall
    as lambda grows. So the bands are found by walking the upper envelope of the lines
    ``gain - lam * shortfall``: from the current winner, the next one is the safer frontier
    plan whose line crosses it soonest.
    """
    if lam_max <= 0:
        raise ValueError("lam_max must be > 0")
    front = efficient_frontier(ranking)
    # Greediest first: at lambda = 0 the winner is the largest gain.
    pts = front.sort_values("gain_s", ascending=False).reset_index(drop=True)
    bands: list[AppetiteBand] = []
    cur, lam = 0, 0.0
    while True:
        g0, s0 = pts.loc[cur, "gain_s"], pts.loc[cur, "shortfall_s"]
        nxt, cross = None, lam_max
        for j in range(cur + 1, len(pts)):
            g1, s1 = pts.loc[j, "gain_s"], pts.loc[j, "shortfall_s"]
            if s0 - s1 <= TIE_S:
                continue
            at = (g0 - g1) / (s0 - s1)  # where the two lines meet
            if lam - TIE_S <= at < cross:
                nxt, cross = j, at
        bands.append(
            AppetiteBand(
                label=str(pts.loc[cur, "label"]),
                lam_from=float(lam),
                lam_to=float(min(cross, lam_max)),
                gain_s=float(g0),
                shortfall_s=float(s0),
            )
        )
        if nxt is None:
            return bands
        cur, lam = nxt, max(cross, lam)
