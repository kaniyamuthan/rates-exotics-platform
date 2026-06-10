# Interest-Rate Exotics Analytics Platform

A compact but functional quantitative library for **Bermudan swaption pricing,
model calibration, and risk**, built around a Hull-White one-factor model. The
project walks the full rates stack — from yield-curve construction up to a
calibrated short-rate model with two independent Bermudan pricing engines that
are validated to agree.

> Two independent numerical engines (a trinomial tree and Longstaff-Schwartz
> Monte Carlo) price the same Bermudan and agree within Monte Carlo error. That
> agreement is the project's correctness proof.

![LSM converging to the tree price](figures/tree_vs_lsm.png)

## What it does

- **Yield curve** — discount factors, forward rates, instantaneous forwards, and
  a sequential bootstrap from par swap rates.
- **Swaps & swaptions** — par swap rate, annuity/PV01, swap valuation.
- **European swaptions** — closed-form Black (lognormal) and Bachelier (normal).
- **Volatility smile** — SABR (Hagan normal-vol expansion) with calibration of
  `(alpha, rho, nu)` at fixed `beta`.
- **Hull-White 1F** — affine zero-coupon bonds fit to the curve, and closed-form
  European swaptions via Jamshidian's decomposition.
- **Calibration** — fit Hull-White `(a, sigma)` to a co-terminal European strip.
- **Bermudan pricing** — a Hull-White **trinomial tree** and a **Longstaff-Schwartz**
  Monte Carlo, cross-validated against each other and the closed-form European.
- **Risk** — bucketed delta (per curve pillar), model vega, scenario PnL, and a
  simple portfolio aggregator.

## Results from the demo

A 5y annual payer Bermudan, ATM, exercisable in years 1–4, on the demo curve:

| Quantity | Value |
|---|---|
| Trinomial tree | 226.81 bp |
| Longstaff-Schwartz | 226.41 ± 0.85 bp |
| Best co-terminal European | 130.52 bp |
| Early-exercise premium | ≈ 96 bp |

The Bermudan exceeds its most valuable European (a no-arbitrage requirement),
and the tree and Monte Carlo prices agree within the MC confidence interval.

## Install & run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r requirements.txt
python examples/demo.py     # prints a full report, writes figures/
pytest -q                   # runs the validation suite (7 tests)
```

## Repository layout

```
src/rates/
  curve.py          # DiscountCurve, bootstrap_from_par_swaps
  instruments.py    # VanillaSwap (annuity, par rate, value), Swaption
  black.py          # Black + Bachelier European swaptions, vol conversion
  sabr.py           # Hagan normal vol + SABR calibration
  hull_white.py     # HW model: bonds, ZBO, Jamshidian European swaption
  calibration.py    # calibrate HW to a European strip
  tree.py           # Bermudan via Hull-White trinomial tree
  lsm.py            # Bermudan via Longstaff-Schwartz Monte Carlo
  risk.py           # bucketed delta, vega, scenarios, Portfolio
tests/test_core.py  # the validation chain
examples/demo.py    # end-to-end demo + figures
```

## The concepts behind it (read before discussing in an interview)

These are the points an interviewer will probe — they are all implemented here.

- **Discount factor** `DF(0,T)` is the atom: every price is `sum(cashflow * DF)`.
- **Forward rate** over `[T1,T2]`: `(DF(T1)/DF(T2) - 1)/tau`.
- **Par swap rate** `S = (DF(start) - DF(end)) / A`, where the **annuity**
  `A = sum tau_i DF(T_i)`. A payer swap is worth `(S - K) * A`.
- **Annuity measure**: under the annuity numeraire the forward swap rate is a
  martingale, which is *why* a Black/Bachelier formula prices a swaption.
- **Bachelier vs Black**: rates markets quote *normal* vols because rates can be
  negative, which breaks lognormal Black.
- **SABR** parameters: `alpha` (level), `beta` (backbone), `rho` (skew),
  `nu` (smile curvature).
- **Hull-White**: `dr = (theta(t) - a r) dt + sigma dW`; `theta(t)` is chosen to
  fit today's curve exactly, so the model reprices all input bonds by
  construction (a unit test verifies this to 1e-7).
- **Jamshidian**: a European swaption decomposes into a portfolio of options on
  zero-coupon bonds, giving a closed form under Hull-White.
- **Why a Bermudan needs a model of the whole curve**: at each exercise date you
  must value the *remaining* swap, so a single-rate model is not enough.
- **Longstaff-Schwartz**: estimate the continuation value by regressing realized
  discounted future cashflows on basis functions of the state, using only
  in-the-money paths; exercise where intrinsic beats the estimate; value with
  *realized* cashflows. The estimated (suboptimal) exercise rule makes the price
  **low-biased**.

## Validation suite

`pytest` checks: the curve reprices its inputs; Hull-White reprices the curve;
the closed-form European matches a Bachelier reprice; a single-exercise tree
reproduces the Jamshidian European; the tree and LSM Bermudan agree within MC
error; and the Bermudan dominates its best co-terminal European.

## Extensions / future work

Natural next steps that raise this from "strong student project" to research:
shifted SABR for negative strikes and a full vol cube; adjoint algorithmic
differentiation (AAD) for all Greeks at near-constant cost; a two-factor
Hull-White (G2++) to capture curve twists; a model-risk study comparing prices
and Greeks across models; PnL attribution; and an ML surrogate for the LSM
pricer.

## Disclaimer

Educational/research code. Not investment advice and not production-hardened.
