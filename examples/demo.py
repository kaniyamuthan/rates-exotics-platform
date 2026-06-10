"""End-to-end demo of the rates exotics platform.

Run from the repo root:

    python examples/demo.py

It builds a curve, fits a SABR smile, calibrates Hull-White to a co-terminal
European strip, prices a 5y annual Bermudan payer swaption with both the
trinomial tree and Longstaff-Schwartz, checks they agree, computes risk, and
(if matplotlib is installed) writes figures to ./figures/.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rates import (  # noqa: E402
    DiscountCurve,
    VanillaSwap,
    bachelier_swaption,
    HullWhite,
    calibrate_hull_white,
    bermudan_swaption_tree,
    bermudan_swaption_lsm,
    calibrate_sabr,
    sabr_normal_vol,
    bucketed_delta,
    vega,
    Portfolio,
)
from scipy.optimize import brentq  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def line(title):
    print("\n" + "=" * 68 + "\n" + title + "\n" + "=" * 68)


def main():
    line("1. Yield curve")
    t = np.array([0.5, 1, 2, 3, 5, 7, 10])
    z = np.array([0.030, 0.032, 0.035, 0.037, 0.040, 0.042, 0.043])
    curve = DiscountCurve(t, z)
    print(f"DF(1y)={curve.df(1):.6f}  DF(5y)={curve.df(5):.6f}  DF(10y)={curve.df(10):.6f}")
    print(f"1y1y forward = {curve.forward_rate(1, 2) * 100:.4f}%")

    line("2. SABR smile calibration (5y expiry, normal vols)")
    F = 0.04
    strikes = np.array([0.02, 0.03, 0.04, 0.05, 0.06])
    market_vols = np.array([0.0112, 0.0098, 0.0090, 0.0093, 0.0103])
    sabr = calibrate_sabr(F, 5.0, strikes, market_vols, beta=0.5)
    print("fitted:", {k: round(v, 4) for k, v in sabr.items()})

    line("3. Hull-White calibration to co-terminal Europeans")
    calset = []
    for E in [1, 2, 3, 4]:
        sw = VanillaSwap(E, 5 - E, 1)
        s = sw.par_rate(curve)
        A = sw.annuity(curve)
        tgt = bachelier_swaption(s, s, E, 0.0090, A, True)
        calset.append(dict(expiry=E, swap=sw, strike=s, payer=True, target_price=tgt))
    hw, rep = calibrate_hull_white(curve, calset, fix_a=0.05)
    print(f"a={rep['a']:.4f}  sigma={rep['sigma']:.5f}  rmse={rep['rmse']:.2e}")

    line("4. Bermudan swaption: tree vs Longstaff-Schwartz")
    pay = np.array([1.0, 2, 3, 4, 5])
    tau = np.ones(5)
    K = VanillaSwap(0, 5, 1).par_rate(curve)
    print(f"5y annual payer Bermudan, ATM strike K={K:.4f}, exercise yrs 1-4")
    tree = bermudan_swaption_tree(hw, pay, tau, K, [1, 2, 3, 4], True, steps_per_year=48)
    lsm, se = bermudan_swaption_lsm(hw, pay, tau, K, [1, 2, 3, 4], True,
                                    steps_per_year=24, n_paths=60000, seed=7)
    best_euro = max(
        hw.european_swaption(E, VanillaSwap(E, 5 - E, 1),
                             VanillaSwap(E, 5 - E, 1).par_rate(curve), True)
        for E in [1, 2, 3, 4]
    )
    print(f"  tree                = {tree * 1e4:8.2f} bp of notional")
    print(f"  Longstaff-Schwartz  = {lsm * 1e4:8.2f} +/- {se * 1e4:.2f} bp")
    print(f"  best co-term Euro   = {best_euro * 1e4:8.2f} bp  (Bermudan must exceed)")
    print(f"  early-exercise premium = {(tree - best_euro) * 1e4:.2f} bp")

    line("5. Risk: bucketed delta and vega")
    price_fn = lambda c: bermudan_swaption_tree(
        HullWhite(c, hw.a, hw.sigma), pay, tau, K, [1, 2, 3, 4], True, steps_per_year=24
    )
    deltas = bucketed_delta(price_fn, curve)
    for ti, d in zip(curve.t, deltas):
        print(f"  delta {ti:>4.1f}y pillar : {d * 1e4:8.4f} (PnL per 1bp, x1e4)")
    v = vega(lambda s: bermudan_swaption_tree(
        HullWhite(curve, hw.a, s), pay, tau, K, [1, 2, 3, 4], True, steps_per_year=24), hw.sigma)
    print(f"  model vega           : {v * 1e4:8.4f} (PnL per 1bp vol, x1e4)")

    line("6. Portfolio scenario PnL (parallel rate shocks)")
    book = Portfolio().add("bermudan", price_fn)
    grid = book.scenario_grid(curve, [-0.01, -0.005, 0.0, 0.005, 0.01])
    for shock, pnl in grid.items():
        print(f"  {shock * 1e4:+6.0f}bp : PnL = {pnl * 1e4:+8.2f} bp")

    _make_figures(curve, F, strikes, market_vols, sabr, hw, pay, tau, K)
    print("\nDone.")


def _make_figures(curve, F, strikes, market_vols, sabr, hw, pay, tau, K):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("\n(matplotlib not available; skipping figures)")
        return
    os.makedirs(FIG_DIR, exist_ok=True)

    # curve + instantaneous forwards
    tt = np.linspace(0.1, 10, 200)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tt, curve.zero_rate(tt) * 100, label="zero rate")
    ax.plot(tt, curve.instantaneous_forward(tt) * 100, label="instantaneous forward")
    ax.set_xlabel("maturity (y)"); ax.set_ylabel("rate (%)")
    ax.set_title("Zero curve and instantaneous forward curve"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "curve.png"), dpi=120)

    # SABR smile
    ks = np.linspace(0.015, 0.065, 100)
    model = [sabr_normal_vol(F, k, 5.0, sabr["alpha"], sabr["beta"],
                             sabr["rho"], sabr["nu"]) for k in ks]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks * 100, np.array(model) * 1e4, label="SABR fit")
    ax.scatter(strikes * 100, market_vols * 1e4, color="k", zorder=5, label="market")
    ax.set_xlabel("strike (%)"); ax.set_ylabel("normal vol (bp)")
    ax.set_title("SABR smile calibration (5y)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "sabr_smile.png"), dpi=120)

    # tree vs LSM convergence in number of paths
    paths = [5000, 10000, 20000, 40000, 80000]
    tree_ref = bermudan_swaption_tree(hw, pay, tau, K, [1, 2, 3, 4], True, steps_per_year=64)
    means, ses = [], []
    for n in paths:
        p, s = bermudan_swaption_lsm(hw, pay, tau, K, [1, 2, 3, 4], True,
                                     steps_per_year=24, n_paths=n, seed=3)
        means.append(p * 1e4); ses.append(s * 1e4)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(paths, means, yerr=np.array(ses) * 1.96, fmt="o-", capsize=4,
                label="LSM (95% CI)")
    ax.axhline(tree_ref * 1e4, color="r", ls="--", label="trinomial tree")
    ax.set_xscale("log"); ax.set_xlabel("MC paths"); ax.set_ylabel("price (bp)")
    ax.set_title("Bermudan: LSM convergence to the tree price"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "tree_vs_lsm.png"), dpi=120)

    print(f"\nFigures written to {os.path.abspath(FIG_DIR)}")


if __name__ == "__main__":
    main()
