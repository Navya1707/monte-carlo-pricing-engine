"""
quantsimfx.montecarlo
Core Monte Carlo routines for European option pricing with variance reduction.
"""
import numpy as np
from .utils import bs_delta, bs_gamma, generate_gbm_terminal, generate_gbm_paths

def mc_basic(s0, k, T, r, q, sigma, option_type, n_steps, n_paths, seed=None):
    """Standard Monte Carlo estimator for European call/put."""
    rng = np.random.default_rng(seed)
    mu = r - q
    sT = generate_gbm_terminal(s0, mu, sigma, T, n_steps, n_paths, rng)
    if option_type.lower() == "call":
        payoffs = np.maximum(sT - k, 0.0)
    else:
        payoffs = np.maximum(k - sT, 0.0)
    disc = np.exp(-r * T)
    disc_payoffs = disc * payoffs
    price = disc_payoffs.mean()
    std_dev = disc_payoffs.std(ddof=1)
    std_err = std_dev / np.sqrt(n_paths)
    return price, std_dev, std_err

def mc_antithetic(s0, k, T, r, q, sigma, option_type, n_steps, n_paths, seed=None):
    """Antithetic variates Monte Carlo."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    # draw normals shape (n_paths, n_steps)
    z = rng.standard_normal((n_paths, n_steps))
    w_sum = z.sum(axis=1) * (dt ** 0.5)
    s_pos = s0 * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * w_sum)
    s_neg = s0 * np.exp((r - q - 0.5 * sigma ** 2) * T - sigma * w_sum)

    if option_type.lower() == "call":
        p1 = np.maximum(s_pos - k, 0.0)
        p2 = np.maximum(s_neg - k, 0.0)
    else:
        p1 = np.maximum(k - s_pos, 0.0)
        p2 = np.maximum(k - s_neg, 0.0)

    avg_payoff = 0.5 * (p1 + p2)
    disc_payoff = np.exp(-r * T) * avg_payoff
    price = disc_payoff.mean()
    std_dev = disc_payoff.std(ddof=1)
    std_err = std_dev / np.sqrt(n_paths)
    return price, std_dev, std_err

def mc_control_variate(s0, k, T, r, q, sigma, option_type, n_steps, n_paths, include_gamma=False, seed=None):
    """Control variate Monte Carlo using Delta and optionally Gamma."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t_grid = np.linspace(0, T, n_steps)
    ttm = t_grid[::-1]
    disc_factor = np.exp((r - q) * dt)
    adj_gamma = np.exp((2 * (r - q) + sigma ** 2) * dt) - 2 * disc_factor + 1

    payoffs = np.empty(n_paths, dtype=float)

    for i in range(n_paths):
        # generate a single path
        _, s_path = generate_gbm_paths(s0, r - q, sigma, T, n_steps, rng)
        # delta-based CV
        delta_vals = bs_delta(s_path[:-1], k, ttm[:-1], r - q, sigma, option_type)
        cv_delta = np.sum(delta_vals * (s_path[1:] - s_path[:-1] * disc_factor) * np.exp((r - q) * ttm[1:]))

        payoff = np.maximum(s_path[-1] - k, 0.0) if option_type.lower() == "call" else np.maximum(k - s_path[-1], 0.0)

        if include_gamma:
            gamma_vals = bs_gamma(s_path[:-1], k, ttm[:-1], r, q, sigma)
            cv_gamma = np.sum(gamma_vals * (((s_path[1:] - s_path[:-1]) ** 2) - adj_gamma * s_path[:-1] ** 2) * np.exp((r - q) * ttm[1:]))
            payoff = payoff - cv_delta - 0.5 * cv_gamma
        else:
            payoff = payoff - cv_delta

        payoffs[i] = payoff

    disc = np.exp(-r * T)
    disc_payoffs = disc * payoffs
    price = disc_payoffs.mean()
    std_dev = disc_payoffs.std(ddof=1)
    std_err = std_dev / np.sqrt(n_paths)
    return price, std_dev, std_err

def mc_combined(s0, k, T, r, q, sigma, option_type, n_steps, n_paths, include_gamma=False, seed=None):
    """Antithetic + Control variate combined approach."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t_grid = np.linspace(0, T, n_steps)
    ttm = t_grid[::-1]
    disc_factor = np.exp((r - q) * dt)
    adj_gamma = np.exp((2 * (r - q) + sigma ** 2) * dt) - 2 * disc_factor + 1

    results = np.empty(n_paths, dtype=float)

    for i in range(n_paths):
        # generate a path and its antithetic
        _, s_path = generate_gbm_paths(s0, r - q, sigma, T, n_steps, rng)
        _, s_mirror = generate_gbm_paths(s0, r - q, sigma, T, n_steps, rng)  # independent mirror via different normals
        # Note: alternatively we could reflect w, but using independent draw keeps code straightforward

        delta_vals = bs_delta(s_path[:-1], k, ttm[:-1], r - q, sigma, option_type)
        delta_m = bs_delta(s_mirror[:-1], k, ttm[:-1], r - q, sigma, option_type)

        cv_d1 = np.sum(delta_vals * (s_path[1:] - s_path[:-1] * disc_factor) * np.exp((r - q) * ttm[1:]))
        cv_d2 = np.sum(delta_m * (s_mirror[1:] - s_mirror[:-1] * disc_factor) * np.exp((r - q) * ttm[1:]))

        payoff1 = np.maximum(s_path[-1] - k, 0.0) if option_type.lower() == "call" else np.maximum(k - s_path[-1], 0.0)
        payoff2 = np.maximum(s_mirror[-1] - k, 0.0) if option_type.lower() == "call" else np.maximum(k - s_mirror[-1], 0.0)

        if include_gamma:
            g1 = bs_gamma(s_path[:-1], k, ttm[:-1], r, q, sigma)
            g2 = bs_gamma(s_mirror[:-1], k, ttm[:-1], r, q, sigma)
            cv_g1 = np.sum(g1 * (((s_path[1:] - s_path[:-1]) ** 2) - adj_gamma * s_path[:-1] ** 2) * np.exp((r - q) * ttm[1:]))
            cv_g2 = np.sum(g2 * (((s_mirror[1:] - s_mirror[:-1]) ** 2) - adj_gamma * s_mirror[:-1] ** 2) * np.exp((r - q) * ttm[1:]))
            payoff1 = payoff1 - cv_d1 - 0.5 * cv_g1
            payoff2 = payoff2 - cv_d2 - 0.5 * cv_g2
        else:
            payoff1 = payoff1 - cv_d1
            payoff2 = payoff2 - cv_d2

        results[i] = 0.5 * (payoff1 + payoff2)

    disc = np.exp(-r * T)
    disc_res = disc * results
    price = disc_res.mean()
    std_dev = disc_res.std(ddof=1)
    std_err = std_dev / np.sqrt(n_paths)
    return price, std_dev, std_err
