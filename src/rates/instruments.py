"""Interest rate swaps and swaptions.

A vanilla swap exchanges a fixed leg for a floating leg. The two quantities that
drive everything downstream are:

    annuity  A = sum_i tau_i * DF(T_i)          (a.k.a. the "level" / PV01*1e4)
    par rate S = (DF(T_start) - DF(T_end)) / A

Payer (pay fixed, receive float) value per unit notional = (S - K) * A.
"""

from __future__ import annotations

import numpy as np


class VanillaSwap:
    """A forward-starting fixed-vs-float swap.

    Parameters
    ----------
    start   : swap start (year-fraction). 0 for a spot swap.
    tenor   : length of the swap in years
    freq    : fixed-leg payment frequency per year
    notional: notional amount
    """

    def __init__(self, start, tenor, freq=1, notional=1.0):
        self.start = float(start)
        self.tenor = float(tenor)
        self.freq = int(freq)
        self.notional = float(notional)
        tau = 1.0 / self.freq
        n = int(round(self.tenor * self.freq))
        self.pay_times = np.array([self.start + (i + 1) * tau for i in range(n)])
        self.taus = np.full(n, tau)

    def annuity(self, curve):
        return float(np.sum(self.taus * curve.df(self.pay_times)))

    def par_rate(self, curve):
        df_start = float(curve.df(self.start))
        df_end = float(curve.df(self.pay_times[-1]))
        return (df_start - df_end) / self.annuity(curve)

    def value(self, curve, fixed_rate, payer=True):
        """PV per the swap's notional. payer=True means pay fixed/receive float."""
        S = self.par_rate(curve)
        A = self.annuity(curve)
        sign = 1.0 if payer else -1.0
        return sign * (S - fixed_rate) * A * self.notional


class Swaption:
    """A (European exercise reference) swaption on a VanillaSwap.

    Bermudan exercise is handled by the tree / LSM pricers, which take the
    underlying swap schedule and a list of exercise dates directly.
    """

    def __init__(self, swap: VanillaSwap, strike, expiry=None, payer=True):
        self.swap = swap
        self.strike = float(strike)
        self.expiry = float(swap.start if expiry is None else expiry)
        self.payer = bool(payer)
