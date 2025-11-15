"""
Demo script showing usage of implemented methods.
This script can be run as: python examples/demo_pricing.py
"""
from quantsimfx import mc_basic, mc_antithetic, mc_control_variate, mc_combined

def main():
    S0 = 100.0
    K = 100.0
    T = 1.0
    r = 0.01
    q = 0.0
    sigma = 0.2
    n_steps = 252
    n_paths = 10000
    opt = "Call"

    print("QuantSimFX demo")
    print("----------------")

    price, sd, se = mc_basic(S0, K, T, r, q, sigma, opt, n_steps, n_paths, seed=42)
    print(f"Basic MC:       price={price:.6f}, sd={sd:.6f}, se={se:.6f}")

    price, sd, se = mc_antithetic(S0, K, T, r, q, sigma, opt, n_steps, n_paths, seed=42)
    print(f"Antithetic MC:  price={price:.6f}, sd={sd:.6f}, se={se:.6f}")

    price, sd, se = mc_control_variate(S0, K, T, r, q, sigma, opt, n_steps, n_paths, include_gamma=False, seed=42)
    print(f"Delta CV MC:    price={price:.6f}, sd={sd:.6f}, se={se:.6f}")

    price, sd, se = mc_control_variate(S0, K, T, r, q, sigma, opt, n_steps, n_paths, include_gamma=True, seed=42)
    print(f"Delta+Gamma CV: price={price:.6f}, sd={sd:.6f}, se={se:.6f}")

    price, sd, se = mc_combined(S0, K, T, r, q, sigma, opt, n_steps, n_paths, include_gamma=True, seed=42)
    print(f"Combined AV+CV: price={price:.6f}, sd={sd:.6f}, se={se:.6f}")

if __name__ == "__main__":
    main()
