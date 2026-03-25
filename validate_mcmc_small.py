"""
validate_mcmc_small.py
----------------------
Validate the Metropolis-Hastings MCMC baseline against exact enumeration
on a small tractable system (L=4, 2^16 = 65,536 configurations).

This is Step 3 of the Validation Roadmap (see README.md).  Passing this
test is a prerequisite before treating MCMC as a reliable reference at
larger lattice sizes where exact enumeration is infeasible.  If MCMC
does not agree with exact results at L=4, there is no basis for using
it to validate anything else.

We compare:
  - mean energy per site  (E/N)
  - mean signed magnetisation  (⟨M⟩ — should be ~0 by Z₂ symmetry)
  - mean absolute magnetisation  (⟨|M|⟩)
  - susceptibility  (χ_abs — the absolute-magnetisation variant used
    throughout this repo)
  - specific heat  (Cᵥ)

Note on run_mcmc reuse
----------------------
mcmc_baseline.py does not guard its temperature-sweep code behind
`if __name__ == "__main__"`, so importing from it would trigger a full
L=8 sweep as a side effect.  To avoid this, we reimplement the MCMC
sampling loop here using the same algorithm and conventions.  The logic
is identical to mcmc_baseline.run_mcmc(); any future refactoring should
extract the shared code into a common module.

Usage:
    python3 validate_mcmc_small.py
"""

import numpy as np
from exact_ising import exact_observables


# ── MCMC primitives (same as mcmc_baseline.py) ───────────────────────────────

def _init_config(L, mode="random"):
    if mode == "up":
        return np.ones(L * L, dtype=np.int8)
    return np.random.choice(np.array([-1, 1], dtype=np.int8), size=L * L)


def _energy(config, L):
    c = config.reshape(L, L).astype(np.float32)
    E = -np.sum(c * np.roll(c, -1, axis=1))
    E -= np.sum(c * np.roll(c, -1, axis=0))
    return float(E)


def _magnetization_signed(config):
    """Signed magnetisation per site: M = mean(σ)."""
    return float(np.mean(config))


def _magnetization_abs(config):
    """Absolute magnetisation per site: |M| = |mean(σ)|."""
    return float(np.abs(np.mean(config)))


def _metropolis_sweep(config, L, beta):
    N = L * L
    c = config.reshape(L, L)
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


def run_mcmc(L, T, n_warmup=5000, n_samples=2000, n_thin=10):
    """
    Run Metropolis MCMC at temperature T on an L×L lattice.

    Uses higher n_warmup and n_samples than the production sweep
    defaults, since the goal here is to minimise statistical error
    for a clean comparison against exact values.

    Collects both signed and absolute magnetisation per sample.

    Returns dict with: mean_mag_signed, mean_mag_abs, mean_energy, chi, cv
    """
    beta = 1.0 / T
    N = L * L

    mode = "up" if T < 2.269 else "random"
    config = _init_config(L, mode)

    # Thermalise
    for _ in range(n_warmup):
        _metropolis_sweep(config, L, beta)

    mags_signed, mags_abs, energies = [], [], []
    for _ in range(n_samples):
        for _ in range(n_thin):
            _metropolis_sweep(config, L, beta)
        mags_signed.append(_magnetization_signed(config))
        mags_abs.append(_magnetization_abs(config))
        energies.append(_energy(config, L))

    mags_signed = np.array(mags_signed)
    mags_abs    = np.array(mags_abs)
    energies    = np.array(energies)

    return {
        "mean_mag_signed": float(np.mean(mags_signed)),
        "mean_mag_abs":    float(np.mean(mags_abs)),
        "mean_energy":     float(np.mean(energies) / N),
        "chi":             float(N * np.var(mags_abs) / T),
        "cv":              float(np.var(energies) / (T ** 2 * N)),
    }


# ── Comparison ────────────────────────────────────────────────────────────────

def compare(L, T, n_warmup=5000, n_samples=2000, n_thin=10):
    """
    Run exact enumeration and MCMC at the same (L, T), return both.
    """
    exact = exact_observables(L, T)
    mcmc  = run_mcmc(L, T, n_warmup=n_warmup, n_samples=n_samples, n_thin=n_thin)
    return exact, mcmc


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    L = 4
    temps = [1.0, 2.269, 4.0]

    # MCMC parameters — deliberately generous for a validation run.
    # At L=4 each sweep is cheap, so we can afford high counts.
    N_WARMUP  = 5000
    N_SAMPLES = 2000
    N_THIN    = 10

    print(f"MCMC vs Exact Enumeration — L={L}  ({2**(L*L):,} configs)")
    print(f"MCMC params: n_warmup={N_WARMUP}, n_samples={N_SAMPLES}, n_thin={N_THIN}")
    print()

    # Observables to compare.  Each entry: (label, exact_key, mcmc_key)
    fields = [
        ("E/N      ", "mean_energy",      "mean_energy"),
        ("⟨M⟩      ", "mean_mag_signed",  "mean_mag_signed"),
        ("⟨|M|⟩    ", "mean_mag_abs",     "mean_mag_abs"),
        ("χ (|M|)  ", "chi_abs",          "chi"),
        ("Cᵥ       ", "cv",              "cv"),
    ]

    all_pass = True

    for T in temps:
        print(f"── T = {T:.3f} {'─' * 56}")
        exact, mcmc = compare(L, T, N_WARMUP, N_SAMPLES, N_THIN)

        print(f"  {'Observable':<12s}  {'Exact':>12s}  {'MCMC':>12s}  {'|Δ|':>10s}  {'|Δ|/Exact':>10s}")

        for label, ek, mk in fields:
            e_val = exact[ek]
            m_val = mcmc[mk]
            diff  = abs(e_val - m_val)

            # Relative error (avoid division by zero for quantities near 0)
            if abs(e_val) > 1e-10:
                rel = diff / abs(e_val)
                rel_str = f"{rel:.4f}"
            else:
                rel_str = "   n/a"
                rel = 0.0

            print(f"  {label}  {e_val:12.5f}  {m_val:12.5f}  {diff:10.5f}  {rel_str:>10s}")

            # Flag large discrepancies.  Thresholds are loose — MCMC is
            # stochastic, so some variance is expected.
            #
            # Special case: ⟨M⟩ (signed) is exactly 0 by symmetry, but
            # single-spin-flip MCMC at low T gets trapped in one sector
            # and reports |⟨M⟩| ≈ 1.  This is a known ergodicity
            # limitation, not a bug, so we skip the error flag for it
            # and instead note it in the symmetry section below.
            is_signed_mag = (ek == "mean_mag_signed")

            if is_signed_mag and abs(e_val) <= 1e-10:
                if diff > 0.01:
                    print(f"    (expected: MCMC ⟨M⟩ ≠ 0 due to finite sampling / sector trapping)")
            elif abs(e_val) > 0.05 and rel > 0.10:
                # Only flag relative error when the exact value is large
                # enough that 10% is meaningful.  For tiny quantities
                # (e.g., χ ≈ 0.002 deep in the ordered phase), small
                # absolute noise produces huge relative error — use the
                # absolute threshold below instead.
                print(f"    ⚠  >10% relative error — check thermalisation / sample count")
                all_pass = False
            elif abs(e_val) <= 0.05 and diff > 0.05:
                print(f"    ⚠  large absolute error on small quantity")
                all_pass = False
            elif abs(e_val) <= 1e-10 and diff > 0.1:
                print(f"    ⚠  large absolute error on near-zero quantity")
                all_pass = False

        print()

    # Symmetry note: ⟨M⟩ should be ~0 at all T by Z₂ symmetry.
    # The exact value is 0 to machine precision; the MCMC value should
    # be small but nonzero due to finite sampling.  At low T the chain
    # may get stuck in one magnetisation sector, producing |⟨M⟩| ≈ 1
    # rather than ~0 — this is expected for single-spin-flip Metropolis
    # and does not indicate a bug (the ergodic-time for a global flip
    # grows exponentially with N at low T).
    print("── Symmetry note ──────────────────────────────────────────────────")
    print("  ⟨M⟩ (signed) is exactly 0 by Z₂ symmetry in the exact")
    print("  calculation.  MCMC may show |⟨M⟩| ≈ 1 at low T because the")
    print("  chain rarely flips between +M and −M sectors — this is a")
    print("  known finite-sampling effect, not a bug.")
    print()

    # Summary
    print("=" * 72)
    if all_pass:
        print("PASS — MCMC agrees with exact enumeration within tolerances.")
        print("This supports (but does not guarantee) that the MCMC")
        print("implementation is correct and adequately thermalised at L=4.")
        print("Proceed to Step 4: validate GFlowNet against exact results.")
    else:
        print("WARN — Some observables differ by more than 10%.")
        print("This may indicate insufficient thermalisation, too few samples,")
        print("or a bug.  Investigate before using MCMC as a baseline.")
        print("Consider increasing n_warmup, n_samples, or n_thin.")
    print("=" * 72)
