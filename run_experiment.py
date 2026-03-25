"""
run_experiment.py
-----------------
Prototype temperature-sweep script: trains a fresh GFlowNet at each
temperature and evaluates thermodynamic observables.

Supports two modes:
  - "three_temp_check" (default): trains at T = 1.0, 2.269, 4.0 only.
    This is a fast sanity check (Step 5 of the Validation Roadmap) and
    should be run before committing to the full sweep.
  - "full_sweep": trains across the full temperature grid from T = 0.5
    to T = 4.5 with a fine grid near Tc ≈ 2.269.

Results should not be treated as validated until earlier Validation
Roadmap stages have been completed (see README.md).

Saves results/gflownet_sweep.npz (or results/gflownet_three_temp.npz
for the three-temperature check).

Usage:
    python run_experiment.py                     # three_temp_check (recommended first)
    python run_experiment.py three_temp_check    # same as above
    python run_experiment.py full_sweep          # full temperature grid
"""

import sys
import os
import numpy as np
import torch
from tqdm import tqdm

from ising_gflownet import train_gflownet, evaluate_gflownet

os.makedirs("results", exist_ok=True)

# ── Mode selection ─────────────────────────────────────────────────────────
# Recommended workflow: run "three_temp_check" first to verify the model
# produces reasonable observables at T well below, near, and well above Tc.
# Only proceed to "full_sweep" if the three-temperature results look sane.
MODE = sys.argv[1] if len(sys.argv) > 1 else "three_temp_check"
assert MODE in ("three_temp_check", "mini_sweep", "full_sweep"), \
    f"Unknown mode '{MODE}'. Use 'three_temp_check', 'mini_sweep', or 'full_sweep'."

# ── Hyperparameters ─────────────────────────────────────────────────────────
# batch_size=32 was chosen based on the L=4 exact-validation study:
# susceptibility near Tc was much more sensitive to batch size than to
# doubling training steps (χ error dropped from ~15% to ~6% when going
# from batch_size=16 to 32, while doubling n_steps barely moved it).
# Larger batches give more diverse gradient signal per step, improving
# mode coverage where the Boltzmann distribution is broadest.
#
# n_steps=500 is a moderate default.  The three-temperature check is
# fast enough to try higher values if needed.
L           = 8       # lattice size (8×8 = 64 spins)
N_STEPS     = 1000    # training steps per temperature (increased from 500
                      # after three_temp_check showed T=1.0 still undertrained
                      # at 500 steps — low-T policy needs more iterations to
                      # converge on the sharply peaked Boltzmann landscape)
BATCH_SIZE  = 32      # trajectories per training step
HIDDEN_DIM  = 128
LR          = 1e-3
N_EVAL      = 500     # evaluation samples per temperature

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"Mode:   {MODE}")

# ── Temperature grid ─────────────────────────────────────────────────────────
if MODE == "three_temp_check":
    temperatures = np.array([1.0, 2.269, 4.0])
elif MODE == "mini_sweep":
    # 11 points: sparse coverage below/above Tc, denser near the critical region
    temperatures = np.array([0.8, 1.0, 1.2, 1.8, 2.0, 2.15, 2.269, 2.35, 2.5, 3.0, 4.0])
else:
    # Full sweep: coarse below/above the critical region, fine near Tc
    T_low  = np.arange(0.5,  1.80, 0.20)
    T_fine = np.arange(1.80, 2.85, 0.05)
    T_high = np.arange(2.85, 4.60, 0.20)
    temperatures = np.unique(np.round(np.concatenate([T_low, T_fine, T_high]), 3))

print(f"Temperature grid: {len(temperatures)} points  "
      f"[{temperatures[0]:.2f} … {temperatures[-1]:.2f}]")
print(f"Training: n_steps={N_STEPS}, batch_size={BATCH_SIZE}, "
      f"hidden_dim={HIDDEN_DIM}, lr={LR}, n_eval={N_EVAL}")
print()

# ── Results containers ───────────────────────────────────────────────────────
keys = ["T", "mean_mag", "mean_energy", "chi", "cv", "log_Z", "final_loss"]
results = {k: [] for k in keys}

# ── Main sweep ───────────────────────────────────────────────────────────────
for T in tqdm(temperatures, desc="Temperature sweep"):
    model, losses = train_gflownet(
        L=L,
        T=float(T),
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        hidden_dim=HIDDEN_DIM,
        lr=LR,
        device=DEVICE,
        verbose=False,
    )

    metrics = evaluate_gflownet(model, L, float(T), n_samples=N_EVAL, device=DEVICE)

    results["T"].append(float(T))
    results["mean_mag"].append(metrics["mean_mag"])
    results["mean_energy"].append(metrics["mean_energy"])
    results["chi"].append(metrics["chi"])
    results["cv"].append(metrics["cv"])
    results["log_Z"].append(metrics["log_Z"])
    results["final_loss"].append(float(losses[-1]))

    print(
        f"  T={T:.2f}  |M|={metrics['mean_mag']:.3f}  "
        f"E/N={metrics['mean_energy']:.3f}  "
        f"χ={metrics['chi']:.3f}  Cv={metrics['cv']:.3f}  "
        f"logZ={metrics['log_Z']:.2f}  loss={losses[-1]:.4f}"
    )

# ── Save ─────────────────────────────────────────────────────────────────────
# NOTE: These results are preliminary.  Observable estimates may carry
# systematic bias from undertrained models and statistical noise from
# finite evaluation sets.  Interpret alongside exact small-system
# benchmarks and MCMC comparison before drawing conclusions.
if MODE == "three_temp_check":
    out_path = "results/gflownet_three_temp.npz"
elif MODE == "mini_sweep":
    out_path = "results/gflownet_mini_sweep.npz"
else:
    out_path = "results/gflownet_sweep.npz"

np.savez(out_path, **{k: np.array(v) for k, v in results.items()})
print(f"\nSaved → {out_path}")

# Quick sanity check: temperature of χ peak
T_arr   = np.array(results["T"])
chi_arr = np.array(results["chi"])
T_peak  = T_arr[np.argmax(chi_arr)]
print(f"Susceptibility peak at T = {T_peak:.3f}  (Tc_Onsager = 2.269)")

if MODE == "three_temp_check":
    print("\nThis was a three-temperature spot check.")
    print("If results look reasonable, run: python run_experiment.py full_sweep")
