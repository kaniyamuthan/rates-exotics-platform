"""Risk: bucketed delta, vega, scenario PnL, and portfolio aggregation.

For exotics, sensitivities are computed by bump-and-revalue: perturb an input,
reprice, difference. Delta is bucketed per curve pillar (the trader hedges each
tenor separately); vega bumps the model vol. Scenarios fully revalue under a
shocked market, which captures the gamma/cross effects that linear Greeks miss.
"""

from __future__ import annotations

import copy
import numpy as np

from .curve import DiscountCurve
from .hull_white import HullWhite


def _bump_curve(curve: DiscountCurve, bump, pillar=None):
    z = curve.z.copy()
    if pillar is None:
        z = z + bump
    else:
        z[pillar] += bump
    return DiscountCurve(curve.t.copy(), z)


def bucketed_delta(price_fn, curve, bump=1e-4):
    """Sensitivity to a 1bp bump of each curve pillar zero rate.

    price_fn(curve) -> price. Returns array of per-pillar deltas (PnL per 1bp).
    """
    base = price_fn(curve)
    deltas = np.zeros(len(curve.t))
    for i in range(len(curve.t)):
        up = price_fn(_bump_curve(curve, bump, pillar=i))
        deltas[i] = (up - base) / bump * 1e-4  # PnL per 1bp move
    return deltas


def parallel_delta(price_fn, curve, bump=1e-4):
    """Total DV01: PnL for a 1bp parallel shift of the whole curve."""
    base = price_fn(curve)
    up = price_fn(_bump_curve(curve, bump))
    return (up - base) / bump * 1e-4


def vega(price_fn_sigma, sigma, bump=1e-4):
    """Sensitivity to a 1bp bump of the model vol. price_fn_sigma(sigma)->price."""
    base = price_fn_sigma(sigma)
    up = price_fn_sigma(sigma + bump)
    return (up - base) / bump * 1e-4


def scenario_pnl(price_fn, curve, rate_shocks):
    """Full-revaluation PnL under a set of parallel rate shocks (in decimals)."""
    base = price_fn(curve)
    out = {}
    for s in rate_shocks:
        shocked = _bump_curve(curve, s)
        out[s] = price_fn(shocked) - base
    return out


class Portfolio:
    """A book of trades. Each trade is a callable price_fn(curve)->price plus a
    sign/notional already baked in. Aggregation reprices the whole book under a
    single consistent market state."""

    def __init__(self):
        self.trades = []  # list of (name, price_fn)

    def add(self, name, price_fn):
        self.trades.append((name, price_fn))
        return self

    def value(self, curve):
        return sum(fn(curve) for _, fn in self.trades)

    def parallel_dv01(self, curve, bump=1e-4):
        return parallel_delta(self.value, curve, bump)

    def scenario_grid(self, curve, rate_shocks):
        return scenario_pnl(self.value, curve, rate_shocks)
