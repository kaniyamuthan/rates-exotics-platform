"""Yield curve construction: discount factors, forward rates, bootstrapping.

The curve is stored as pillar times and continuously-compounded zero rates,
interpolated linearly in the zero rate. The discount factor is

    DF(0, T) = exp(-z(T) * T).

This is the atomic object the whole platform sits on: every price is ultimately
a sum of (cashflow * discount factor).
"""

from __future__ import annotations

import numpy as np


class DiscountCurve:
    """A zero curve exposing discount factors and forward rates.

    Parameters
    ----------
    pillar_times : array of year-fractions (must be increasing, > 0)
    zero_rates   : continuously-compounded zero rates at those pillars
    """

    def __init__(self, pillar_times, zero_rates):
        self.t = np.asarray(pillar_times, dtype=float)
        self.z = np.asarray(zero_rates, dtype=float)
        if np.any(np.diff(self.t) <= 0):
            raise ValueError("pillar_times must be strictly increasing")
        if self.t[0] <= 0:
            raise ValueError("pillar_times must be positive")

    def zero_rate(self, T):
        """Continuously-compounded zero rate at time T (flat extrapolation)."""
        T = np.asarray(T, dtype=float)
        return np.interp(T, self.t, self.z)

    def df(self, T):
        """Discount factor DF(0, T)."""
        T = np.asarray(T, dtype=float)
        z = self.zero_rate(T)
        return np.exp(-z * np.where(T > 0, T, 0.0)) * (T > 0) + (T <= 0) * 1.0

    def forward_rate(self, T1, T2):
        """Simply-compounded forward rate over [T1, T2]."""
        tau = T2 - T1
        return (self.df(T1) / self.df(T2) - 1.0) / tau

    def instantaneous_forward(self, t, h=1e-4):
        """Instantaneous forward f(0,t) = -d/dt ln DF(0,t), by central diff."""
        t = np.asarray(t, dtype=float)
        tl = np.maximum(t - h, 1e-8)
        tr = t + h
        return -(np.log(self.df(tr)) - np.log(self.df(tl))) / (tr - tl)

    @classmethod
    def flat(cls, rate, max_t=40.0, n=80):
        """Convenience: a flat continuously-compounded curve."""
        t = np.linspace(max_t / n, max_t, n)
        return cls(t, np.full_like(t, float(rate)))


def bootstrap_from_par_swaps(maturities, par_rates, freq=1):
    """Bootstrap a discount curve from annually/semiannually paying par swaps.

    Assumes the swap fixed legs pay on a regular grid with year-fraction 1/freq,
    and that pillar maturities are at the swap maturities. Solves sequentially:
    each swap, given all shorter discount factors, pins one new discount factor.

    par condition for a swap maturing at T_n:
        S * sum_i tau_i DF(T_i) = 1 - DF(T_n)

    Parameters
    ----------
    maturities : increasing integer-or-half-year maturities (years)
    par_rates  : par swap rates (decimal) at those maturities
    freq       : fixed-leg payments per year (1 = annual, 2 = semiannual)
    """
    maturities = list(maturities)
    par_rates = list(par_rates)
    tau = 1.0 / freq

    # Full payment grid out to the longest maturity.
    Tmax = maturities[-1]
    n_pay = int(round(Tmax * freq))
    pay_times = np.array([(i + 1) * tau for i in range(n_pay)])

    df = {}  # time -> discount factor
    df[0.0] = 1.0

    prev_annuity = 0.0
    prev_T = 0.0
    for T, S in zip(maturities, par_rates):
        # Payment times strictly inside (prev_T, T] that we still need to solve.
        seg = pay_times[(pay_times > prev_T + 1e-9) & (pay_times <= T + 1e-9)]
        # For all but the last payment in the segment we interpolate the zero
        # rate linearly between the last known pillar and the unknown DF(T).
        # To keep the bootstrap closed-form we assume DF varies log-linearly in
        # time across the segment, so DF at intermediate points is determined by
        # DF(prev_T) and the unknown DF(T). We solve the single par equation.
        last_known_T = prev_T
        last_known_df = df[prev_T] if prev_T in df else 1.0

        def seg_df(tt, dfT):
            # log-linear interpolation between (last_known_T, last_known_df)
            # and (T, dfT)
            if T == last_known_T:
                return dfT
            w = (tt - last_known_T) / (T - last_known_T)
            return last_known_df ** (1 - w) * dfT ** w

        # Solve par equation for DF(T): S * (prev_annuity + sum tau*seg_df) = 1 - DF(T)
        # seg_df depends on DF(T) (log-linear), so solve by simple fixed point /
        # bisection on DF(T).
        lo, hi = 1e-8, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            annuity = prev_annuity + sum(tau * seg_df(tt, mid) for tt in seg)
            resid = S * annuity - (1.0 - mid)
            # resid increasing in mid? as mid up, annuity up, (1-mid) down => resid up
            if resid > 0:
                hi = mid
            else:
                lo = mid
        dfT = 0.5 * (lo + hi)
        # store DFs on the segment grid
        for tt in seg:
            df[float(tt)] = float(seg_df(tt, dfT))
        prev_annuity = prev_annuity + sum(tau * df[float(tt)] for tt in seg)
        prev_T = T

    times = np.array(sorted(t for t in df if t > 0))
    dfs = np.array([df[t] for t in times])
    zeros = -np.log(dfs) / times
    return DiscountCurve(times, zeros)
