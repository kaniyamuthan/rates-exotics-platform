"""Calibrate Hull-White to a set of European swaptions.

For a Bermudan we calibrate to the *co-terminal* European swaptions (each
expiring on one of the Bermudan's exercise dates, all sharing the final swap
maturity). This makes the exotic price consistent with the vanilla market the
trader can actually hedge in.

We fit (a, sigma) by least squares to the target European prices. a is weakly
identified by prices alone, so it can optionally be fixed.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .hull_white import HullWhite
from .instruments import VanillaSwap


def calibrate_hull_white(curve, calibration_set, fix_a=None):
    """Fit Hull-White (a, sigma) to target European swaption prices.

    Parameters
    ----------
    curve : DiscountCurve
    calibration_set : list of dicts with keys
        expiry, swap (VanillaSwap), strike, payer, target_price
    fix_a : if given, only sigma is fitted and a is held at this value.

    Returns
    -------
    HullWhite model, and a fit report dict.
    """
    targets = np.array([c["target_price"] for c in calibration_set])

    def model_prices(a, sigma):
        hw = HullWhite(curve, a, sigma)
        return np.array(
            [
                hw.european_swaption(c["expiry"], c["swap"], c["strike"], c["payer"])
                for c in calibration_set
            ]
        )

    if fix_a is not None:
        def resid(x):
            return model_prices(fix_a, x[0]) - targets

        sol = least_squares(resid, [0.01], bounds=([1e-5], [0.20]))
        a_hat, sigma_hat = fix_a, sol.x[0]
    else:
        def resid(x):
            return model_prices(x[0], x[1]) - targets

        sol = least_squares(
            resid, [0.05, 0.01], bounds=([1e-4, 1e-5], [1.0, 0.20])
        )
        a_hat, sigma_hat = sol.x

    hw = HullWhite(curve, a_hat, sigma_hat)
    fitted = model_prices(a_hat, sigma_hat)
    report = {
        "a": float(a_hat),
        "sigma": float(sigma_hat),
        "rmse": float(np.sqrt(np.mean((fitted - targets) ** 2))),
        "target_prices": targets.tolist(),
        "fitted_prices": fitted.tolist(),
    }
    return hw, report
