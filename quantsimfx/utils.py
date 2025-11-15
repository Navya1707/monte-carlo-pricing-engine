"""
quantsimfx.utils
Utility functions: Black-Scholes Greeks and GBM path generation
"""
import numpy as np
from scipy.stats import norm

def bs_delta(spot, strike, ttm, rate, vol, opt_type):
    """Black-Scholes Delta for call/put.
    Accepts scalars or numpy arrays for spot and/or ttm.
    """
    # handle scalar ttm edge-case
    ttm = np.asarray(ttm, dtype=float)
    safe_ttm = np.where(ttm == 0, 1e-12, ttm)
    d1 = (np.log(spot / strike) + (rate + 0.5 * vol ** 2) * safe_ttm) / (vol * np.sqrt(safe_ttm))
    if isinstance(opt_type, str) and opt_type.lower() == "call":
        return norm.cdf(d1)
    return norm.cdf(d1) - 1

def bs_gamma(spot, strike, ttm, rate, div, vol):
    """Black-Scholes Gamma. Works with numpy arrays."""
    ttm = np.asarray(ttm, dtype=float)
    safe_ttm = np.where(ttm == 0, 1e-12, ttm)
    d1 = (np.log(spot / strike) + (rate - div + 0.5 * vol ** 2) * safe_ttm) / (vol * np.sqrt(safe_ttm))
    pdf_d1 = norm.pdf(d1)
    return np.exp(-div * safe_ttm) * pdf_d1 / (spot * vol * np.sqrt(safe_ttm))

def generate_gbm_terminal(s0, mu, sigma, T, steps, n_paths, rng=None):
    """Generate terminal prices S_T for GBM under drift mu.
    Uses standard normal increments and simple accumulation of Brownian motion.
    Returns an array of shape (n_paths,).
    """
    if rng is None:
        rng = np.random.default_rng()
    dt = T / steps
    # sample N(0,1) of shape (n_paths, steps)
    z = rng.standard_normal(size=(n_paths, steps))
    w_sum = z.sum(axis=1) * (dt ** 0.5)  # sum of increments
    sT = s0 * np.exp((mu - 0.5 * sigma ** 2) * T + sigma * w_sum)
    return sT

def generate_gbm_paths(s0, mu, sigma, T, steps, rng=None):
    """Generate a single GBM path over time-grid (0..steps-1).
    Returns (time_grid, s_path) where s_path has length 'steps'.
    This helper is used in per-path control variate computations.
    """
    if rng is None:
        rng = np.random.default_rng()
    dt = T / steps
    z = rng.standard_normal(size=steps)
    w = z.cumsum() * (dt ** 0.5)
    t = np.linspace(0, T, steps)
    s_path = s0 * np.exp((mu - 0.5 * sigma ** 2) * t + sigma * w)
    return t, s_path
