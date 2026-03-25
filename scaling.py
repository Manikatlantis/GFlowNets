"""
scaling.py
----------
Exploratory finite-size scaling analysis of the 2D Ising model using
GFlowNets.

Runs the temperature sweep for multiple lattice sizes L = 6, 8, 10, 12
near the critical region, then:
  - Finds the susceptibility peak location T*(L) for each L
  - Plots χ_max vs L  (expected to scale as L^{γ/ν} = L^{7/4} for
    correct Boltzmann samples — whether the GFlowNet achieves this is
    an open question)
  - Plots T*(L) vs 1/L  (should extrapolate toward Tc as L → ∞)
  - Overlays susceptibility curves χ(T) for all sizes

This is the last step in the Validation Roadmap (see README.md) and
its outputs should only be interpreted after the GFlowNet and MCMC
have been validated against exact small-system results.  Without that
foundation, extracted exponents could be artifacts of sampling error
or undertraining.

Saves:
    results/scaling_L{L}.npz  for each L
    results/scaling_summary.npz
    results/09_scaling_chi.png
    results/10_scaling_peak_vs_L.png
    results/11_scaling_T_peak_vs_invL.png

Usage:
    python scaling.py
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from ising_gflownet import train_gflownet, evaluate_gflownet

os.makedirs("results", exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
# Lightweight exploratory defaults.  The adaptive n_steps formula below
# gives 300–900 steps depending on L; whether this is enough for
# convergence at each size (especially L=12 with 2^144 states) has not
# been verified.  N_EVAL=200 produces noisy χ estimates, which directly
# affect the peak height and location used in the scaling fits.
LATTICE_SIZES = [6, 8, 10, 12]
N_EVAL        = 200
BATCH_SIZE    = 16
LR            = 1e-3
HIDDEN_DIM    = 128

# Temperature range: only the fine critical region
T_FINE = np.round(np.arange(1.80, 2.85, 0.05), 3)

TC        = 2.269
GAMMA_NU  = 7 / 4   # known critical exponent ratio for 2D Ising

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── Dark theme ────────────────────────────────────────────────────────────────
BG    = "#0a0a0f"
PANEL = "#12121a"
TEXT  = "#e0dfe6"
GRID  = "#2a2a3a"
COLORS = ["#00d4ff", "#ff6b9d", "#ffd166", "#a3e635", "#c084fc"]

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT, "xtick.color": TEXT,
    "ytick.color": TEXT, "text.color": TEXT,
    "legend.facecolor": PANEL, "legend.edgecolor": GRID,
    "grid.color": GRID, "grid.alpha": 0.5,
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
})


def savefig(fig, name):
    path = f"results/{name}"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {path}")


# ── Sweep ─────────────────────────────────────────────────────────────────────
# IMPORTANT: This lattice-size sweep is downstream of all other validation.
# The scaling analysis assumes the GFlowNet produces sufficiently accurate
# Boltzmann samples at each L.  If earlier validation stages (exact
# enumeration at small L, MCMC comparison, spot-checks at L=8) have not
# been passed, the scaling results below are not interpretable — a fitted
# exponent near 1.75 could be coincidence rather than evidence of correct
# critical scaling.
all_data = {}   # L → dict with T, chi, mean_mag, cv

for L in LATTICE_SIZES:
    cache_path = f"results/scaling_L{L}.npz"

    # Load cached results if available
    if os.path.exists(cache_path):
        print(f"\nLoading cached L={L} from {cache_path}")
        d = np.load(cache_path)
        all_data[L] = {k: d[k] for k in d.files}
        continue

    print(f"\n=== L = {L} ({L*L} spins) ===")
    n_steps = 300 + 100 * (L - 6)   # more steps for larger lattices

    res = {"T": [], "chi": [], "mean_mag": [], "cv": [], "final_loss": []}

    for T in tqdm(T_FINE, desc=f"L={L}"):
        model, losses = train_gflownet(
            L=L, T=float(T),
            n_steps=n_steps,
            batch_size=BATCH_SIZE,
            hidden_dim=HIDDEN_DIM,
            lr=LR,
            device=DEVICE,
            verbose=False,
        )
        metrics = evaluate_gflownet(model, L, float(T), n_samples=N_EVAL, device=DEVICE)

        res["T"].append(float(T))
        res["chi"].append(metrics["chi"])
        res["mean_mag"].append(metrics["mean_mag"])
        res["cv"].append(metrics["cv"])
        res["final_loss"].append(float(losses[-1]))

        print(f"  T={T:.2f}  χ={metrics['chi']:.3f}  |M|={metrics['mean_mag']:.3f}")

    np.savez(cache_path, **{k: np.array(v) for k, v in res.items()})
    all_data[L] = {k: np.array(v) for k, v in res.items()}
    print(f"Saved → {cache_path}")


# ── Extract peak info ─────────────────────────────────────────────────────────
# NOTE: Peak location is limited by the temperature grid resolution
# (Δ=0.05), so T* values have a discretisation uncertainty of ~0.025.
# Peak height χ_max is a single number from a noisy curve (N_EVAL=200),
# so the scaling fit inherits this noise at every data point.
chi_max_list = []
T_peak_list  = []
L_list       = []

for L in LATTICE_SIZES:
    d    = all_data[L]
    T_arr = d["T"]
    chi   = d["chi"]
    idx   = np.argmax(chi)

    chi_max_list.append(chi[idx])
    T_peak_list.append(T_arr[idx])
    L_list.append(L)
    print(f"L={L:2d}:  χ_max = {chi[idx]:.3f}  at  T* = {T_arr[idx]:.3f}")

L_arr       = np.array(L_list, dtype=float)
chi_max_arr = np.array(chi_max_list)
T_peak_arr  = np.array(T_peak_list)

np.savez(
    "results/scaling_summary.npz",
    L=L_arr, chi_max=chi_max_arr, T_peak=T_peak_arr,
)

# ── Plot 9: Susceptibility curves for all L ───────────────────────────────────

def plot_chi_all():
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, L in enumerate(LATTICE_SIZES):
        d = all_data[L]
        ax.plot(d["T"], d["chi"], "o-", color=COLORS[i], lw=1.8, ms=4,
                label=f"L = {L}")
    ax.axvline(TC, color="#ff4d6d", lw=1.2, ls="--", alpha=0.85,
               label=f"$T_c$ = {TC}")
    ax.set_xlabel("Temperature T")
    ax.set_ylabel(r"Susceptibility $\chi$")
    ax.set_title("Susceptibility vs T for Different Lattice Sizes")
    ax.legend()
    ax.grid(True)
    savefig(fig, "09_scaling_chi.png")


# ── Plot 10: χ_max vs L ──────────────────────────────────────────────────────
# NOTE: A fitted slope near γ/ν = 1.75 would be suggestive of correct
# critical scaling, but is not proof unless the sampler has already been
# validated against exact results at small L.  With only 4 data points,
# a two-parameter fit has very limited discriminating power — many
# functional forms could produce a similar slope by chance.

def plot_chi_max_vs_L():
    fig, ax = plt.subplots(figsize=(7, 5))

    ax.scatter(L_arr, chi_max_arr, color="#ffd166", s=80, zorder=5, label="GFlowNet data")

    # Fit power law in log-log space
    if len(L_arr) >= 2:
        log_L   = np.log(L_arr)
        log_chi = np.log(chi_max_arr)
        slope, intercept = np.polyfit(log_L, log_chi, 1)
        L_fit = np.linspace(L_arr.min(), L_arr.max(), 50)
        ax.plot(L_fit, np.exp(intercept) * L_fit ** slope, "--",
                color="#00d4ff", lw=1.5,
                label=f"Fit: $L^{{{slope:.2f}}}$")
        # Known exponent line for comparison
        A = chi_max_arr[0] / L_arr[0] ** GAMMA_NU
        ax.plot(L_fit, A * L_fit ** GAMMA_NU, ":",
                color="#ff6b9d", lw=1.5,
                label=f"Known: $L^{{7/4}}$ = $L^{{1.75}}$")

    ax.set_xlabel("L")
    ax.set_ylabel(r"$\chi_{\max}$")
    ax.set_title(r"Peak Susceptibility vs Lattice Size  ($\chi_{\max} \sim L^{\gamma/\nu}$)")
    ax.legend()
    ax.grid(True)
    savefig(fig, "10_scaling_peak_vs_L.png")


# ── Plot 11: T*(L) vs 1/L (extrapolates toward Tc) ───────────────────────────

def plot_T_peak_vs_invL():
    fig, ax = plt.subplots(figsize=(7, 5))

    inv_L = 1.0 / L_arr
    ax.scatter(inv_L, T_peak_arr, color="#ffd166", s=80, zorder=5, label="GFlowNet")

    # Linear extrapolation T*(L) = Tc + a/L
    if len(L_arr) >= 2:
        slope, intercept = np.polyfit(inv_L, T_peak_arr, 1)
        x_fit = np.linspace(0, inv_L.max() * 1.1, 100)
        ax.plot(x_fit, intercept + slope * x_fit, "--",
                color="#00d4ff", lw=1.5,
                label=f"Linear fit → $T_c$ = {intercept:.3f}")

    ax.axhline(TC, color="#ff4d6d", lw=1.2, ls=":", alpha=0.85,
               label=f"Onsager $T_c$ = {TC}")
    ax.set_xlabel("1/L")
    ax.set_ylabel("$T^*(L)$  (peak location)")
    ax.set_title(r"$T^*(L)$ vs $1/L$ — Extrapolation to Thermodynamic Limit")
    ax.legend()
    ax.grid(True)
    savefig(fig, "11_scaling_T_peak_vs_invL.png")


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    plot_chi_all()
    plot_chi_max_vs_L()
    plot_T_peak_vs_invL()
    print("\nExploratory finite-size scaling analysis complete.")
