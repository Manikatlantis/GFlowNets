"""
plot_results.py
---------------
Generate all publication-quality plots from the saved sweep results.

Expects:
    results/gflownet_sweep.npz
    results/mcmc_sweep.npz

Outputs (saved to results/):
    01_magnetization.png
    02_energy.png
    03_susceptibility.png
    04_specific_heat.png
    05_log_Z.png
    06_comparison.png
    07_sample_configs.png   (requires ising_gflownet.py)
    08_loss_profile.png

Usage:
    python plot_results.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap

os.makedirs("results", exist_ok=True)

# ── Dark-theme style ──────────────────────────────────────────────────────────
BG       = "#0a0a0f"
PANEL    = "#12121a"
TEXT     = "#e0dfe6"
GRID     = "#2a2a3a"
C_GFN    = "#00d4ff"   # cyan  — GFlowNet
C_MCMC   = "#ff6b9d"   # pink  — MCMC
C_ACCENT = "#ffd166"   # yellow accent
TC_LINE  = "#ff4d6d"   # critical temperature marker

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    PANEL,
    "axes.edgecolor":    GRID,
    "axes.labelcolor":   TEXT,
    "axes.titlecolor":   TEXT,
    "xtick.color":       TEXT,
    "ytick.color":       TEXT,
    "text.color":        TEXT,
    "legend.facecolor":  PANEL,
    "legend.edgecolor":  GRID,
    "grid.color":        GRID,
    "grid.alpha":        0.5,
    "font.size":         12,
    "axes.titlesize":    14,
    "axes.labelsize":    13,
})

TC = 2.269   # Onsager exact critical temperature

# ── Load data ────────────────────────────────────────────────────────────────

def load(path):
    if not os.path.exists(path):
        print(f"[warn] {path} not found — skipping plots that need it.")
        return None
    return np.load(path)

gfn  = load("results/gflownet_sweep.npz")
mcmc = load("results/mcmc_sweep.npz")

# ── Helper: annotate Tc ───────────────────────────────────────────────────────

def vline_tc(ax):
    ax.axvline(TC, color=TC_LINE, lw=1.2, ls="--", alpha=0.85, label=f"$T_c$ = {TC}")


def savefig(fig, name):
    path = f"results/{name}"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1: Magnetisation vs T
# ─────────────────────────────────────────────────────────────────────────────

def plot_magnetization():
    fig, ax = plt.subplots(figsize=(8, 5))
    if gfn  is not None:
        ax.plot(gfn["T"],  gfn["mean_mag"],  "o-", color=C_GFN,  lw=1.8, ms=4, label="GFlowNet")
    if mcmc is not None:
        ax.plot(mcmc["T"], mcmc["mean_mag"], "s-", color=C_MCMC, lw=1.8, ms=4, label="MCMC")
    vline_tc(ax)
    ax.set_xlabel("Temperature T")
    ax.set_ylabel(r"Mean $|M|$ per site")
    ax.set_title("Magnetisation vs Temperature")
    ax.legend()
    ax.grid(True)
    savefig(fig, "01_magnetization.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2: Energy per site vs T
# ─────────────────────────────────────────────────────────────────────────────

def plot_energy():
    fig, ax = plt.subplots(figsize=(8, 5))
    if gfn  is not None:
        ax.plot(gfn["T"],  gfn["mean_energy"],  "o-", color=C_GFN,  lw=1.8, ms=4, label="GFlowNet")
    if mcmc is not None:
        ax.plot(mcmc["T"], mcmc["mean_energy"], "s-", color=C_MCMC, lw=1.8, ms=4, label="MCMC")
    vline_tc(ax)
    ax.set_xlabel("Temperature T")
    ax.set_ylabel("Energy per site  $E/N$")
    ax.set_title("Energy per Site vs Temperature")
    ax.legend()
    ax.grid(True)
    savefig(fig, "02_energy.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3: Susceptibility vs T
# ─────────────────────────────────────────────────────────────────────────────

def plot_susceptibility():
    fig, ax = plt.subplots(figsize=(8, 5))
    if gfn  is not None:
        ax.plot(gfn["T"],  gfn["chi"],  "o-", color=C_GFN,  lw=1.8, ms=4, label="GFlowNet")
    if mcmc is not None:
        ax.plot(mcmc["T"], mcmc["chi"], "s-", color=C_MCMC, lw=1.8, ms=4, label="MCMC")
    vline_tc(ax)
    ax.set_xlabel("Temperature T")
    ax.set_ylabel(r"Susceptibility $\chi = N\,\mathrm{Var}(|M|)/T$")
    ax.set_title("Magnetic Susceptibility vs Temperature")
    ax.legend()
    ax.grid(True)
    savefig(fig, "03_susceptibility.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4: Specific heat vs T
# ─────────────────────────────────────────────────────────────────────────────

def plot_specific_heat():
    fig, ax = plt.subplots(figsize=(8, 5))
    if gfn  is not None:
        ax.plot(gfn["T"],  gfn["cv"],  "o-", color=C_GFN,  lw=1.8, ms=4, label="GFlowNet")
    if mcmc is not None:
        ax.plot(mcmc["T"], mcmc["cv"], "s-", color=C_MCMC, lw=1.8, ms=4, label="MCMC")
    vline_tc(ax)
    ax.set_xlabel("Temperature T")
    ax.set_ylabel(r"Specific heat $C_v = \mathrm{Var}(E)/(T^2 N)$")
    ax.set_title("Specific Heat vs Temperature")
    ax.legend()
    ax.grid(True)
    savefig(fig, "04_specific_heat.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 5: Learned log Z vs T
# ─────────────────────────────────────────────────────────────────────────────

def plot_log_Z():
    if gfn is None:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(gfn["T"], gfn["log_Z"], "o-", color=C_ACCENT, lw=1.8, ms=4,
            label="GFlowNet  $\\log Z$")
    vline_tc(ax)
    ax.set_xlabel("Temperature T")
    ax.set_ylabel("Learned  $\\log Z$")
    ax.set_title("GFlowNet Partition Function Estimate vs Temperature")
    ax.legend()
    ax.grid(True)
    savefig(fig, "05_log_Z.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 6: GFlowNet vs MCMC comparison (2-panel: |M| and χ)
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison():
    if gfn is None or mcmc is None:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(gfn["T"],  gfn["mean_mag"],  "o-", color=C_GFN,  lw=1.8, ms=4, label="GFlowNet")
    ax1.plot(mcmc["T"], mcmc["mean_mag"], "s-", color=C_MCMC, lw=1.8, ms=4, label="MCMC")
    vline_tc(ax1)
    ax1.set_xlabel("Temperature T");  ax1.set_ylabel(r"$|M|$")
    ax1.set_title("Magnetisation"); ax1.legend(); ax1.grid(True)

    ax2.plot(gfn["T"],  gfn["chi"],  "o-", color=C_GFN,  lw=1.8, ms=4, label="GFlowNet")
    ax2.plot(mcmc["T"], mcmc["chi"], "s-", color=C_MCMC, lw=1.8, ms=4, label="MCMC")
    vline_tc(ax2)
    ax2.set_xlabel("Temperature T");  ax2.set_ylabel(r"$\chi$")
    ax2.set_title("Susceptibility"); ax2.legend(); ax2.grid(True)

    fig.suptitle("GFlowNet vs MCMC — Phase Transition Detection", fontsize=15, y=1.02)
    savefig(fig, "06_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 7: Sample spin configurations at T << Tc, T ≈ Tc, T >> Tc
# ─────────────────────────────────────────────────────────────────────────────

def plot_sample_configs():
    """Generate one sample config per regime from the trained GFlowNet."""
    try:
        import torch
        from ising_gflownet import train_gflownet, evaluate_gflownet
    except ImportError:
        print("[warn] Could not import ising_gflownet — skipping config plot.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L = 8

    regimes = [
        (1.0, "T = 1.0  (ordered)"),
        (2.27, "T = 2.27  (critical)"),
        (4.0, "T = 4.0  (disordered)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    cmap = ListedColormap([C_MCMC, C_GFN])   # −1 → pink, +1 → cyan

    for ax, (T, label) in zip(axes, regimes):
        print(f"  training quick model at {label} …")
        model, _ = train_gflownet(L=L, T=T, n_steps=200, batch_size=8, device=device)
        metrics   = evaluate_gflownet(model, L, T, n_samples=8, device=device)
        cfg = metrics["configs"][0].reshape(L, L)

        im = ax.imshow(cfg, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    fig.suptitle("GFlowNet Sampled Configurations", fontsize=14)
    plt.colorbar(im, ax=axes[-1], fraction=0.046, pad=0.04,
                 label="Spin  (−1 / +1)")
    savefig(fig, "07_sample_configs.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 8: Training loss profile
# ─────────────────────────────────────────────────────────────────────────────

def plot_loss():
    if gfn is None or "final_loss" not in gfn:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(gfn["T"], gfn["final_loss"], "o-", color=C_ACCENT, lw=1.8, ms=4)
    vline_tc(ax)
    ax.set_xlabel("Temperature T")
    ax.set_ylabel("Final TB Loss (last step)")
    ax.set_title("Training Loss at Convergence vs Temperature")
    ax.grid(True)
    savefig(fig, "08_loss_profile.png")


# ── Run all plots ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating plots …")
    plot_magnetization()
    plot_energy()
    plot_susceptibility()
    plot_specific_heat()
    plot_log_Z()
    plot_comparison()
    plot_loss()
    plot_sample_configs()   # last — trains small models, slower
    print("\nDone. All plots saved to results/")
