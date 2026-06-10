"""Interest-Rate Exotics Analytics Platform.

A compact but functional library for Bermudan swaption pricing, calibration,
and risk, built around a Hull-White one-factor model.
"""

from .curve import DiscountCurve, bootstrap_from_par_swaps
from .instruments import VanillaSwap, Swaption
from .black import black_swaption, bachelier_swaption, normal_to_lognormal_vol
from .sabr import sabr_normal_vol, calibrate_sabr
from .hull_white import HullWhite
from .calibration import calibrate_hull_white
from .tree import bermudan_swaption_tree
from .lsm import bermudan_swaption_lsm
from .risk import bucketed_delta, vega, scenario_pnl, Portfolio

__all__ = [
    "DiscountCurve",
    "bootstrap_from_par_swaps",
    "VanillaSwap",
    "Swaption",
    "black_swaption",
    "bachelier_swaption",
    "normal_to_lognormal_vol",
    "sabr_normal_vol",
    "calibrate_sabr",
    "HullWhite",
    "calibrate_hull_white",
    "bermudan_swaption_tree",
    "bermudan_swaption_lsm",
    "bucketed_delta",
    "vega",
    "scenario_pnl",
    "Portfolio",
]
