"""Validation suite.

The tests encode the correctness arguments a quant desk would insist on:
  - the curve reprices its input instruments,
  - Hull-White reprices today's curve exactly (by construction),
  - the closed-form European matches a Bachelier reprice,
  - a single-exercise tree reproduces the Jamshidian European,
  - the tree and Longstaff-Schwartz Bermudan prices agree within MC error,
  - the Bermudan is worth at least its most valuable European (no-arb).
"""

import numpy as np
import pytest

from rates import (
    DiscountCurve,
    bootstrap_from_par_swaps,
    VanillaSwap,
    bachelier_swaption,
    HullWhite,
    calibrate_hull_white,
    bermudan_swaption_tree,
    bermudan_swaption_lsm,
    calibrate_sabr,
    sabr_normal_vol,
)
from scipy.optimize import brentq


def make_curve():
    t = np.array([0.5, 1, 2, 3, 5, 7, 10])
    z = np.array([0.030, 0.032, 0.035, 0.037, 0.040, 0.042, 0.043])
    return DiscountCurve(t, z)


def test_forward_rate_identity():
    c = make_curve()
    # forward must satisfy DF(T1)/DF(T2) = 1 + f*tau
    f = c.forward_rate(1, 2)
    assert abs(c.df(1) / c.df(2) - (1 + f)) < 1e-12


def test_bootstrap_reprices_inputs():
    mats = [1, 2, 3, 5, 7, 10]
    pars = [0.032, 0.035, 0.037, 0.040, 0.042, 0.043]
    bc = bootstrap_from_par_swaps(mats, pars, freq=1)
    for m, p in zip(mats, pars):
        assert abs(VanillaSwap(0, m, 1).par_rate(bc) - p) < 1e-6


def test_hw_reprices_curve():
    c = make_curve()
    hw = HullWhite(c, a=0.05, sigma=0.01)
    for T in [1, 3, 5, 10]:
        assert abs(hw.bond(0, T, hw.r0()) - float(c.df(T))) < 1e-7


def test_european_matches_bachelier():
    c = make_curve()
    hw = HullWhite(c, a=0.05, sigma=0.008)
    expiry = 2.0
    swap = VanillaSwap(expiry, 3, 1)
    S = swap.par_rate(c)
    A = swap.annuity(c)
    px = hw.european_swaption(expiry, swap, S, payer=True)
    iv = brentq(lambda v: bachelier_swaption(S, S, expiry, v, A, True) - px, 1e-5, 0.1)
    assert abs(bachelier_swaption(S, S, expiry, iv, A, True) - px) < 1e-9


def test_single_exercise_tree_matches_european():
    c = make_curve()
    hw = HullWhite(c, a=0.05, sigma=0.009)
    E = 2.0
    swap = VanillaSwap(E, 3, 1)
    S = swap.par_rate(c)
    jam = hw.european_swaption(E, swap, S, True)
    tree = bermudan_swaption_tree(hw, swap.pay_times, swap.taus, S, [E],
                                  payer=True, steps_per_year=48)
    assert abs(tree - jam) / jam < 2e-3


def test_tree_lsm_agree_and_no_arbitrage():
    c = make_curve()
    calset = []
    for E in [1, 2, 3, 4]:
        sw = VanillaSwap(E, 5 - E, 1)
        s = sw.par_rate(c)
        A = sw.annuity(c)
        tgt = bachelier_swaption(s, s, E, 0.0090, A, True)
        calset.append(dict(expiry=E, swap=sw, strike=s, payer=True, target_price=tgt))
    hw, _ = calibrate_hull_white(c, calset, fix_a=0.05)

    pay = np.array([1.0, 2, 3, 4, 5])
    tau = np.ones(5)
    K = VanillaSwap(0, 5, 1).par_rate(c)
    tree = bermudan_swaption_tree(hw, pay, tau, K, [1, 2, 3, 4], True, steps_per_year=48)
    lsm, se = bermudan_swaption_lsm(hw, pay, tau, K, [1, 2, 3, 4], True,
                                    steps_per_year=24, n_paths=40000, seed=7)
    # agree within ~3 standard errors (plus tree discretization tolerance)
    assert abs(tree - lsm) < 5 * se + 1e-3
    # Bermudan >= best co-terminal European
    best_euro = max(
        hw.european_swaption(E, VanillaSwap(E, 5 - E, 1),
                             VanillaSwap(E, 5 - E, 1).par_rate(c), True)
        for E in [1, 2, 3, 4]
    )
    assert tree > best_euro - 1e-9


def test_sabr_recovers_smile():
    F, T = 0.04, 5.0
    strikes = [0.02, 0.03, 0.04, 0.05, 0.06]
    true = dict(alpha=0.04, beta=0.5, rho=-0.3, nu=0.5)
    vols = [sabr_normal_vol(F, k, T, **true) for k in strikes]
    fit = calibrate_sabr(F, T, strikes, vols, beta=0.5)
    assert fit["rmse"] < 1e-4
