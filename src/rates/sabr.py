"""SABR stochastic-volatility model for the swaption smile.

SABR posits  dF = alpha F^beta dW1,  d(alpha) = nu alpha dW2,  corr = rho.
Hagan's asymptotic expansion gives a closed-form implied volatility at any
strike. We use the *normal* (Bachelier) vol version since that is the rates
market convention. Four parameters:

    alpha : overall level of vol
    beta  : backbone exponent (0 ~ normal, 1 ~ lognormal) -- usually fixed
    rho   : spot/vol correlation -> controls the skew
    nu    : vol-of-vol -> controls the smile curvature
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def sabr_normal_vol(F, K, T, alpha, beta, rho, nu):
    """Hagan implied *normal* (Bachelier) volatility for SABR."""
    F = float(F)
    K = float(K)
    eps = 1e-9
    if F <= 0 or K <= 0:  # fall back to a shifted-rate friendly small floor
        F = max(F, eps)
        K = max(K, eps)

    one_beta = 1.0 - beta
    FK = F * K

    if abs(F - K) < 1e-8:  # ATM limit
        term = (
            -beta * (2.0 - beta) * alpha ** 2 / (24.0 * F ** (2.0 * one_beta))
            + rho * beta * nu * alpha / (4.0 * F ** one_beta)
            + (2.0 - 3.0 * rho ** 2) / 24.0 * nu ** 2
        )
        return alpha * F ** beta * (1.0 + term * T)

    logFK = np.log(F / K)
    fk_mid = FK ** (one_beta / 2.0)
    z = (nu / alpha) * (FK ** (one_beta / 2.0)) * logFK
    # x(z)
    sqrt_arg = np.sqrt(1.0 - 2.0 * rho * z + z * z)
    xz = np.log((sqrt_arg + z - rho) / (1.0 - rho))
    z_over_x = 1.0 if abs(xz) < 1e-12 else z / xz

    num = alpha * (FK ** (beta / 2.0)) * (
        1.0 + (1.0 / 24.0) * logFK ** 2 + (1.0 / 1920.0) * logFK ** 4
    )
    den = (
        1.0
        + (one_beta ** 2) / 24.0 * logFK ** 2
        + (one_beta ** 4) / 1920.0 * logFK ** 4
    )
    term = (
        -beta * (2.0 - beta) * alpha ** 2 / (24.0 * fk_mid ** 2)
        + rho * beta * nu * alpha / (4.0 * fk_mid)
        + (2.0 - 3.0 * rho ** 2) / 24.0 * nu ** 2
    )
    return (num / den) * z_over_x * (1.0 + term * T)


def calibrate_sabr(F, T, strikes, market_normal_vols, beta=0.5):
    """Fit (alpha, rho, nu) to a smile of market normal vols at fixed beta.

    Returns dict with the fitted parameters and the RMSE of the fit.
    """
    strikes = np.asarray(strikes, dtype=float)
    market = np.asarray(market_normal_vols, dtype=float)

    def resid(params):
        alpha, rho, nu = params
        model = np.array(
            [sabr_normal_vol(F, k, T, alpha, beta, rho, nu) for k in strikes]
        )
        return model - market

    # Reasonable starting guess: alpha from the ATM-ish level.
    atm_idx = int(np.argmin(np.abs(strikes - F)))
    alpha0 = market[atm_idx] / (F ** beta)
    x0 = [max(alpha0, 1e-4), 0.0, 0.3]
    bounds = ([1e-6, -0.999, 1e-4], [10.0, 0.999, 10.0])
    sol = least_squares(resid, x0, bounds=bounds, xtol=1e-12, ftol=1e-12)
    alpha, rho, nu = sol.x
    rmse = float(np.sqrt(np.mean(sol.fun ** 2)))
    return {"alpha": alpha, "beta": beta, "rho": rho, "nu": nu, "rmse": rmse}
