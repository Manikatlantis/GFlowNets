"""
exact_ising.py
--------------
Exact enumeration utilities for the 2D Ising model on small L×L lattices
with periodic boundary conditions.

For L=4 there are 2^16 = 65,536 configurations, which is easily
enumerable.  L=5 (2^25 ≈ 33M) is feasible but slow; L≥6 is impractical.

These exact results serve as unambiguous reference values for validating
the MCMC baseline and GFlowNet sampler at the same lattice size.  This
is Step 2 of the Validation Roadmap (see README.md).

Energy convention
-----------------
Matches ising_gflownet.py:
    H = -Σ_{⟨i,j⟩} σ_i σ_j     (J=1, k=1, periodic BC)
where the sum runs over nearest-neighbour pairs on an L×L square lattice
with periodic boundaries in both directions.

Numerical stability
-------------------
Boltzmann weights exp(-E/T) can span an enormous range.  To avoid
overflow, all thermodynamic sums are computed in log-space using the
log-sum-exp trick:
    log Σ_x exp(a_x)  =  max(a) + log Σ_x exp(a_x - max(a))
This keeps intermediate values in a numerically safe range regardless
of temperature.

Usage:
    python exact_ising.py
"""

import numpy as np
from itertools import product


# ── Energy computation ────────────────────────────────────────────────────────
# Identical convention to ising_gflownet.energy(), reimplemented here to
# avoid importing torch as a dependency for a pure-numpy utility.

def energy(config, L):
    """
    Compute total energy H = -Σ_{⟨i,j⟩} σ_i σ_j for one configuration.

    Parameters
    ----------
    config : array-like, shape (L*L,)
        Spin values in {+1, -1}.
    L : int
        Lattice side length.

    Returns
    -------
    float
        Total energy (not per site).
    """
    c = np.asarray(config, dtype=np.float64).reshape(L, L)
    E = -np.sum(c * np.roll(c, -1, axis=1))   # horizontal bonds
    E -= np.sum(c * np.roll(c, -1, axis=0))    # vertical bonds
    return float(E)


# ── Enumeration ───────────────────────────────────────────────────────────────

def enumerate_configs(L):
    """
    Generate all 2^(L*L) spin configurations on an L×L lattice.

    Parameters
    ----------
    L : int
        Lattice side length.  Practical for L ≤ 4 (65,536 configs).
        L=5 (33M configs) is feasible but requires ~250 MB and minutes.

    Returns
    -------
    configs : np.ndarray, shape (2^(L*L), L*L)
        Each row is a flat spin configuration with values in {+1, -1}.
    """
    N = L * L
    n_configs = 2 ** N
    # Build all binary strings of length N, then map 0→-1, 1→+1
    configs = np.array(list(product([1, -1], repeat=N)), dtype=np.int8)
    assert configs.shape == (n_configs, N)
    return configs


def compute_energies(configs, L):
    """
    Vectorised energy computation for all configurations.

    Parameters
    ----------
    configs : np.ndarray, shape (n_configs, L*L)
    L : int

    Returns
    -------
    np.ndarray, shape (n_configs,)
        Total energy of each configuration.
    """
    c = configs.astype(np.float64).reshape(-1, L, L)
    E = -np.sum(c * np.roll(c, -1, axis=2), axis=(1, 2))   # horizontal
    E -= np.sum(c * np.roll(c, -1, axis=1), axis=(1, 2))    # vertical
    return E


# ── Log-space thermodynamic utilities ─────────────────────────────────────────

def _log_boltzmann_weights(energies, T):
    """
    Compute log-Boltzmann weights: a_x = -E(x) / T.

    Returns the raw log-weights (not normalised).
    """
    return -energies / T


def _logsumexp(a):
    """
    Numerically stable log-sum-exp:  log Σ exp(a_i).

    Subtracts the maximum before exponentiating to prevent overflow.
    """
    a_max = np.max(a)
    return a_max + np.log(np.sum(np.exp(a - a_max)))


def _log_expectation(log_weights, log_Z, values):
    """
    Compute ⟨f⟩ = Σ_x P(x) f(x) using log-weights for stability.

    Parameters
    ----------
    log_weights : array, shape (n,)
        log w(x) = -E(x)/T for each configuration.
    log_Z : float
        log of the partition function: log Σ_x w(x).
    values : array, shape (n,)
        The observable f(x) evaluated at each configuration.

    Returns
    -------
    float
        The exact thermal expectation ⟨f⟩.
    """
    # P(x) = exp(log_w(x) - log_Z)
    log_probs = log_weights - log_Z
    probs = np.exp(log_probs)
    return float(np.sum(probs * values))


# ── Exact observables ────────────────────────────────────────────────────────

def exact_observables(L, T):
    """
    Compute exact thermodynamic observables for the L×L Ising model at
    temperature T by exhaustive enumeration.

    Parameters
    ----------
    L : int
        Lattice side length.  Must be small enough for 2^(L²) enumeration.
    T : float
        Temperature (in units where J=1, k=1).

    Returns
    -------
    dict with keys:
        log_Z          : float  — log of the exact partition function
        mean_mag_signed: float  — ⟨M⟩ where M = (Σσ_i)/N  (signed, per site)
        mean_mag_abs   : float  — ⟨|M|⟩ where |M| = |Σσ_i|/N  (per site)
        mean_energy    : float  — ⟨E⟩/N  (energy per site)
        chi_signed     : float  — N · Var(M) / T  (standard susceptibility
                                   from signed magnetisation fluctuations)
        chi_abs        : float  — N · Var(|M|) / T  (susceptibility from
                                   absolute magnetisation fluctuations;
                                   this is the convention used elsewhere in
                                   this repo by mcmc_baseline.py and
                                   ising_gflownet.py — see note below)
        cv             : float  — Var(E) / (T² · N)  (specific heat per site)

    Notes on susceptibility conventions
    ------------------------------------
    The standard physics definition uses signed magnetisation:
        χ_signed = N · (⟨M²⟩ − ⟨M⟩²) / T

    For a finite system with Z₂ symmetry (no external field), ⟨M⟩ = 0
    by symmetry at all T, so χ_signed = N · ⟨M²⟩ / T.  This is the
    textbook result.

    The absolute-magnetisation variant used in this repo is:
        χ_abs = N · (⟨|M|²⟩ − ⟨|M|⟩²) / T

    Below Tc, χ_abs is typically smaller than χ_signed because taking
    the absolute value removes the sign-flip fluctuations that dominate
    the variance of M.  Both are provided here so that GFlowNet and MCMC
    results can be compared against the matching definition.
    """
    N = L * L

    configs  = enumerate_configs(L)
    energies = compute_energies(configs, L)

    # Log-Boltzmann weights and partition function
    log_w = _log_boltzmann_weights(energies, T)
    log_Z = _logsumexp(log_w)

    # Per-site signed magnetisation for each config: M = mean(σ)
    mag_signed = np.mean(configs.astype(np.float64), axis=1)   # shape (n,)
    mag_abs    = np.abs(mag_signed)

    # Exact expectations via log-space probabilities
    mean_M         = _log_expectation(log_w, log_Z, mag_signed)
    mean_M_abs     = _log_expectation(log_w, log_Z, mag_abs)
    mean_M2        = _log_expectation(log_w, log_Z, mag_signed ** 2)
    mean_M_abs2    = _log_expectation(log_w, log_Z, mag_abs ** 2)
    mean_E         = _log_expectation(log_w, log_Z, energies)
    mean_E2        = _log_expectation(log_w, log_Z, energies ** 2)

    # Susceptibilities
    var_M     = mean_M2 - mean_M ** 2
    var_M_abs = mean_M_abs2 - mean_M_abs ** 2
    chi_signed = N * var_M / T
    chi_abs    = N * var_M_abs / T

    # Specific heat
    var_E = mean_E2 - mean_E ** 2
    cv    = var_E / (T ** 2 * N)

    return {
        "log_Z":           float(log_Z),
        "mean_mag_signed": float(mean_M),
        "mean_mag_abs":    float(mean_M_abs),
        "mean_energy":     float(mean_E / N),
        "chi_signed":      float(chi_signed),
        "chi_abs":         float(chi_abs),
        "cv":              float(cv),
    }


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    L = 4
    N = L * L
    print(f"Exact enumeration for L={L}  ({2**N:,} configurations)\n")

    temps = [1.0, 2.269, 4.0]

    # Header
    print(f"{'T':>8s}  {'log Z':>10s}  {'⟨M⟩':>8s}  {'⟨|M|⟩':>8s}  "
          f"{'E/N':>8s}  {'χ_signed':>10s}  {'χ_abs':>10s}  {'Cᵥ':>8s}")
    print("─" * 88)

    for T in temps:
        obs = exact_observables(L, T)
        print(f"{T:8.3f}  {obs['log_Z']:10.4f}  {obs['mean_mag_signed']:8.5f}  "
              f"{obs['mean_mag_abs']:8.5f}  {obs['mean_energy']:8.5f}  "
              f"{obs['chi_signed']:10.5f}  {obs['chi_abs']:10.5f}  "
              f"{obs['cv']:8.5f}")

    # Sanity checks printed below the table
    print("\n── Sanity checks ──")
    print(f"  Z₂ symmetry:  ⟨M⟩ should be 0 at all T (up to float precision)")
    print(f"  Low T:   ⟨|M|⟩ → 1, χ_abs small")
    print(f"  High T:  ⟨|M|⟩ → 0, χ_signed = N·⟨M²⟩/T since ⟨M⟩=0")
    print(f"  Onsager Tc = 2.269 (infinite lattice); finite-L peak is shifted")
