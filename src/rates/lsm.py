"""Bermudan swaption pricing by Longstaff-Schwartz Monte Carlo.

Monte Carlo runs forward, but early exercise needs a backward "should I hold?"
decision. Longstaff-Schwartz estimates the continuation value by *regressing*
realized discounted future cashflows on basis functions of the current state,
using only in-the-money paths. We then exercise where intrinsic exceeds the
estimated continuation value, and value the option with the resulting *realized*
cashflows (not the fitted regression), which keeps the estimator low-biased.

We simulate the Hull-White auxiliary process x exactly and recover
r = x + alpha(t). The stochastic discount factor uses the trapezoidal integral
of the simulated short rate.
"""

from __future__ import annotations

import numpy as np

from .hull_white import HullWhite


def bermudan_swaption_lsm(
    hw: HullWhite,
    pay_times,
    taus,
    strike,
    exercise_dates,
    payer=True,
    steps_per_year=24,
    n_paths=40000,
    seed=12345,
    poly_degree=2,
):
    """Price a Bermudan swaption via Longstaff-Schwartz. Returns (price, stderr)."""
    a, sigma = hw.a, hw.sigma
    pay_times = np.asarray(pay_times, dtype=float)
    taus = np.asarray(taus, dtype=float)
    T_end = pay_times[-1]
    last_ex = max(exercise_dates)

    M = int(round(last_ex * steps_per_year))
    dt = last_ex / M
    times = np.array([k * dt for k in range(M + 1)])
    alpha = np.array([hw.alpha(t) for t in times])

    # exact OU step coefficients
    e_adt = np.exp(-a * dt)
    std = sigma * np.sqrt((1.0 - np.exp(-2.0 * a * dt)) / (2.0 * a))

    rng = np.random.default_rng(seed)
    half = n_paths // 2
    Z = rng.standard_normal((half, M))
    Z = np.vstack([Z, -Z])  # antithetic variates
    n = Z.shape[0]

    x = np.zeros((n, M + 1))
    for k in range(M):
        x[:, k + 1] = x[:, k] * e_adt + std * Z[:, k]
    r = x + alpha[None, :]

    # cumulative discount: D[:,k] = exp(-trapz integral of r up to t_k)
    integ = np.zeros((n, M + 1))
    integ[:, 1:] = np.cumsum(0.5 * (r[:, :-1] + r[:, 1:]) * dt, axis=1)
    D = np.exp(-integ)

    def exercise_value(t, r_col):
        mask = pay_times > t + 1e-9
        rem_T = pay_times[mask]
        rem_tau = taus[mask]
        if rem_T.size == 0:
            return np.zeros_like(r_col)
        # P(t,T) for each remaining payment, vectorised over paths
        annuity = np.zeros_like(r_col)
        for Ti, ti in zip(rem_T, rem_tau):
            annuity += ti * hw.bond(t, Ti, r_col)
        float_pv = 1.0 - hw.bond(t, T_end, r_col)
        payer_val = float_pv - strike * annuity
        return payer_val if payer else -payer_val

    ex_grid = sorted(int(round(e / dt)) for e in exercise_dates)

    cf = np.zeros(n)        # realized cashflow amount
    cf_idx = np.full(n, -1)  # grid index where the cashflow occurs

    for g in reversed(ex_grid):
        t = times[g]
        ex_val = exercise_value(t, r[:, g])
        itm = ex_val > 1e-12

        # discounted realized future cashflow seen from t_g
        Y = np.zeros(n)
        has_cf = cf_idx >= 0
        sel = has_cf
        Y[sel] = cf[sel] * (D[sel, cf_idx[sel]] / D[sel, g])

        cont_est = np.zeros(n)
        idx = np.where(itm)[0]
        if idx.size > poly_degree + 1:
            xs = x[idx, g]
            X = np.vander(xs, N=poly_degree + 1, increasing=True)
            coef, *_ = np.linalg.lstsq(X, Y[idx], rcond=None)
            cont_est[idx] = X @ coef

        exercise_now = itm & (ex_val > cont_est)
        cf[exercise_now] = ex_val[exercise_now]
        cf_idx[exercise_now] = g

    discounted = np.where(cf_idx >= 0, cf * D[np.arange(n), np.maximum(cf_idx, 0)], 0.0)
    price = float(np.mean(discounted))
    stderr = float(np.std(discounted, ddof=1) / np.sqrt(n))
    return price, stderr
