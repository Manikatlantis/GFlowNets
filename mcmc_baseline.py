"""
mcmc_baseline.py
----------------
Metropolis-Hastings MCMC for the 2D Ising model.

Provides the ground-truth Boltzmann samples to validate the GFlowNet.
Runs the same temperature sweep and saves results/mcmc_sweep.npz.

Usage:
    python mcmc_baseline.py
"""

import os
import numpy as np
from tqdm import tqdm

os.makedirs("results", exist_ok=True)

# ── Ising model helpers ───────────────────────────────────────────────────────

def init_config(L, mode="random"):
    """
    Initialise an L×L spin lattice.

    Parameters
    ----------
    L : int
    mode : str
        "random" — random ±1 spins.
        "up"     — all spins +1 (good warm start below Tc).

    Returns
    -------
    np.ndarray, shape (L*L,), dtype int8
    """
    if mode == "up":
        return np.ones(L * L, dtype=np.int8)
    return np.random.choice(np.array([-1, 1], dtype=np.int8), size=L * L)


def energy(config, L):
    """Total energy H = -J Σ_{<i,j>} σ_i σ_j  (J=1, periodic BC)."""
    c = config.reshape(L, L).astype(np.float32)
    E = -np.sum(c * np.roll(c, -1, axis=1))
    E -= np.sum(c * np.roll(c, -1, axis=0))
    return float(E)


def magnetization(config):
    """Mean absolute magnetization per site."""
    return float(np.abs(np.mean(config)))


def metropolis_sweep(config, L, beta):
    """
    One full Metropolis sweep: attempt N single-spin flip updates.

    Uses the Metropolis acceptance rule:
        accept if ΔE ≤ 0, else accept with probability exp(-β ΔE).

    Parameters
    ----------
    config : np.ndarray, shape (L*L,), dtype int8  — modified in-place
    L      : int
    beta   : float   1/T
    """
    N = L * L
    c = config.reshape(L, L)

    # Vectorised heat-bath style is harder; keep simple loop for clarity.
    for _ in range(N):
        i = np.random.randint(L)
        j = np.random.randint(L)

        spin = c[i, j]
        nb_sum = (
            c[(i + 1) % L, j]
            + c[(i - 1) % L, j]
            + c[i, (j + 1) % L]
            + c[i, (j - 1) % L]
        )
        dE = 2 * spin * nb_sum

        if dE <= 0 or np.random.rand() < np.exp(-beta * dE):
            c[i, j] = -spin

    # config shares memory with c; no copy needed.


def run_mcmc(L, T, n_warmup=2000, n_samples=500, n_thin=5):
    """
    Run Metropolis MCMC at temperature T and return thermodynamic observables.

    Parameters
    ----------
    L        : int
    T        : float
    n_warmup : int    — sweeps discarded for thermalisation
    n_samples : int   — configurations collected after warmup
    n_thin   : int    — sweeps between collected samples (reduces correlation)

    Returns
    -------
    dict with keys: mean_mag, mean_energy, chi, cv
    """
    beta = 1.0 / T
    N    = L * L

    # Warm start: all-up below Tc, random above
    mode = "up" if T < 2.269 else "random"
    config = init_config(L, mode)

    # Thermalise
    for _ in range(n_warmup):
        metropolis_sweep(config, L, beta)

    mags, energies = [], []

    for _ in range(n_samples):
        for _ in range(n_thin):
            metropolis_sweep(config, L, beta)
        mags.append(magnetization(config))
        energies.append(energy(config, L))

    mags     = np.array(mags)
    energies = np.array(energies)

    mean_mag    = float(np.mean(mags))
    mean_energy = float(np.mean(energies) / N)
    chi         = float(N * np.var(mags) / T)
    cv          = float(np.var(energies) / (T ** 2 * N))

    return {
        "mean_mag":    mean_mag,
        "mean_energy": mean_energy,
        "chi":         chi,
        "cv":          cv,
    }


# ── Temperature sweep ─────────────────────────────────────────────────────────
L = 8

T_low  = np.arange(0.5,  1.80, 0.20)
T_fine = np.arange(1.80, 2.85, 0.05)
T_high = np.arange(2.85, 4.60, 0.20)
temperatures = np.unique(np.round(np.concatenate([T_low, T_fine, T_high]), 3))

print(f"MCMC baseline sweep — L={L}, {len(temperatures)} temperatures")

keys = ["T", "mean_mag", "mean_energy", "chi", "cv"]
results = {k: [] for k in keys}

for T in tqdm(temperatures, desc="MCMC sweep"):
    metrics = run_mcmc(L, float(T), n_warmup=3000, n_samples=500, n_thin=5)

    results["T"].append(float(T))
    results["mean_mag"].append(metrics["mean_mag"])
    results["mean_energy"].append(metrics["mean_energy"])
    results["chi"].append(metrics["chi"])
    results["cv"].append(metrics["cv"])

    print(
        f"  T={T:.2f}  |M|={metrics['mean_mag']:.3f}  "
        f"E/N={metrics['mean_energy']:.3f}  "
        f"χ={metrics['chi']:.3f}  Cv={metrics['cv']:.3f}"
    )

out_path = "results/mcmc_sweep.npz"
np.savez(out_path, **{k: np.array(v) for k, v in results.items()})
print(f"\nSaved → {out_path}")

T_arr   = np.array(results["T"])
chi_arr = np.array(results["chi"])
T_peak  = T_arr[np.argmax(chi_arr)]
print(f"MCMC susceptibility peak at T = {T_peak:.3f}  (Tc_exact = 2.269)")
