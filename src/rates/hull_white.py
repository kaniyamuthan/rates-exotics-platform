"""Hull-White one-factor short-rate model.

    dr = (theta(t) - a r) dt + sigma dW

a     : mean-reversion speed
sigma : short-rate volatility
theta : chosen so the model reprices today's curve exactly.

The model is affine: zero-coupon bond prices are
    P(t,T) = A(t,T) exp(-B(t,T) r(t)),
with closed forms for A and B. European swaptions are priced in closed form via
Jamshidian's decomposition into a portfolio of options on zero-coupon bonds.

For simulation / lattices we use the exact decomposition r(t) = x(t) + alpha(t),
where dx = -a x dt + sigma dW (x(0)=0) and
    alpha(t) = f(0,t) + (sigma^2 / (2 a^2)) (1 - e^{-a t})^2.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

from .curve import DiscountCurve


class HullWhite:
    def __init__(self, curve: DiscountCurve, a: float, sigma: float):
        self.curve = curve
        self.a = float(a)
        self.sigma = float(sigma)

    # --- affine coefficients -------------------------------------------------
    def B(self, t, T):
        a = self.a
        return (1.0 - np.exp(-a * (T - t))) / a

    def A(self, t, T):
        """A(t,T) such that P(t,T)=A exp(-B r). Fits the initial curve."""
        a, s = self.a, self.sigma
        PtT = self.curve.df(T)
        Pt = self.curve.df(t)
        Bt = self.B(t, T)
        f0t = self.curve.instantaneous_forward(t)
        lnA = (
            np.log(PtT / Pt)
            + Bt * f0t
            - (s ** 2) / (4.0 * a) * (1.0 - np.exp(-2.0 * a * t)) * Bt ** 2
        )
        return np.exp(lnA)

    def bond(self, t, T, r):
        """Zero-coupon bond price P(t,T) given short rate r at time t."""
        return self.A(t, T) * np.exp(-self.B(t, T) * r)

    def alpha(self, t):
        """r(t) = x(t) + alpha(t) decomposition shift."""
        a, s = self.a, self.sigma
        f0t = self.curve.instantaneous_forward(t)
        return f0t + (s ** 2) / (2.0 * a ** 2) * (1.0 - np.exp(-a * t)) ** 2

    def r0(self):
        return float(self.curve.instantaneous_forward(1e-6))

    # --- options on zero-coupon bonds ---------------------------------------
    def _sigma_p(self, t_opt, T_bond):
        """Vol of log bond price seen from today, for option expiring at t_opt."""
        a, s = self.a, self.sigma
        v = (s ** 2) / (2.0 * a ** 3) * (1.0 - np.exp(-a * (T_bond - t_opt))) ** 2 * (
            1.0 - np.exp(-2.0 * a * t_opt)
        )
        return np.sqrt(v)

    def zbo(self, t_opt, T_bond, strike, call=True):
        """Today's price of a European option on P(t_opt, T_bond)."""
        P_T = self.curve.df(t_opt)
        P_S = self.curve.df(T_bond)
        sp = self._sigma_p(t_opt, T_bond)
        if sp < 1e-14:
            payoff = max(P_S / P_T - strike, 0.0) if call else max(strike - P_S / P_T, 0.0)
            return P_T * payoff
        h = np.log(P_S / (P_T * strike)) / sp + 0.5 * sp
        if call:
            return P_S * norm.cdf(h) - strike * P_T * norm.cdf(h - sp)
        return strike * P_T * norm.cdf(-h + sp) - P_S * norm.cdf(-h)

    # --- European swaption via Jamshidian -----------------------------------
    def european_swaption(self, expiry, swap, strike, payer=True):
        """Closed-form European swaption price (Jamshidian decomposition).

        The fixed leg + notional is treated as a coupon bond. We find the short
        rate r* at expiry that makes the coupon bond worth par, then decompose
        the swaption into a sum of options on zero-coupon bonds struck at the
        bond prices implied by r*.
        """
        pay_times = swap.pay_times
        taus = swap.taus
        # coupon cashflows: strike*tau at each pay date, plus notional 1 at the end
        c = strike * taus
        c = c.copy()
        c[-1] += 1.0  # add notional repayment to last cashflow

        # coupon-bond value at expiry as a function of r
        def coupon_bond(r):
            return float(np.sum(c * self.bond(expiry, pay_times, r)))

        # solve coupon_bond(r*) = 1 (par). Bond price is decreasing in r.
        r_star = brentq(lambda r: coupon_bond(r) - 1.0, -0.50, 0.50, xtol=1e-12)

        # strikes for each zero-bond option
        strikes_i = self.bond(expiry, pay_times, r_star)

        # payer swaption (pay fixed) = put on the coupon bond = sum of ZBP
        # receiver swaption = call on the coupon bond = sum of ZBC
        is_call = not payer
        price = 0.0
        for ci, Ti, Ki in zip(c, pay_times, strikes_i):
            price += ci * self.zbo(expiry, Ti, Ki, call=is_call)
        return float(price) * swap.notional
