"""European swaption pricing: Black (lognormal) and Bachelier (normal).

The market quotes swaption prices as implied volatilities and everyone agrees
on the formula to plug them into. Post-2008 the rates market is dominated by the
*normal* (Bachelier) convention because rates can be negative, which breaks the
lognormal Black model.

Both formulas price an option on the forward swap rate scaled by the annuity:
    price = annuity * E[(S_T - K)^+]    (payer)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def black_swaption(forward, strike, expiry, vol, annuity, payer=True):
    """Black (lognormal) swaption price. vol is a lognormal vol (decimal)."""
    F, K, T = float(forward), float(strike), float(expiry)
    if T <= 0 or vol <= 0:
        intrinsic = max(F - K, 0.0) if payer else max(K - F, 0.0)
        return annuity * intrinsic
    sqrtT = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * vol * vol * T) / (vol * sqrtT)
    d2 = d1 - vol * sqrtT
    if payer:
        px = F * norm.cdf(d1) - K * norm.cdf(d2)
    else:
        px = K * norm.cdf(-d2) - F * norm.cdf(-d1)
    return annuity * px


def bachelier_swaption(forward, strike, expiry, normal_vol, annuity, payer=True):
    """Bachelier (normal) swaption price. normal_vol is an absolute vol (decimal)."""
    F, K, T = float(forward), float(strike), float(expiry)
    if T <= 0 or normal_vol <= 0:
        intrinsic = max(F - K, 0.0) if payer else max(K - F, 0.0)
        return annuity * intrinsic
    std = normal_vol * np.sqrt(T)
    d = (F - K) / std
    if payer:
        px = (F - K) * norm.cdf(d) + std * norm.pdf(d)
    else:
        px = (K - F) * norm.cdf(-d) + std * norm.pdf(d)
    return annuity * px


def normal_to_lognormal_vol(forward, strike, normal_vol):
    """Approximate conversion normal -> lognormal vol (ATM exact at F=K)."""
    F, K = float(forward), float(strike)
    if abs(F - K) < 1e-12:
        return normal_vol / F
    return normal_vol * np.log(F / K) / (F - K)
