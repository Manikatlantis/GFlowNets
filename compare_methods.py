"""
Multi-method comparison for GFNOrg/gflownet grid experiments.

Loads results from all four methods and produces:
    comparison_curves.png      – L1 and KL over training steps, all methods
    comparison_heatmaps.png    – learned distribution heatmap for each method
    comparison_error_maps.png  – |p̂ − p*| error map for each method

Usage:
    python compare_methods.py
"""
import gzip
import itertools
import pickle
import sys

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# ── Config ───────────────────────────────────────────────────────────────────
RESULTS = {
    "FlowNet": "gflownet/results/flownet_20k.pkl.gz",
    "MARS":    "gflownet/results/mars_20k.pkl.gz",
    "MCMC":    "gflownet/results/mcmc_20k.pkl.gz",
    "PPO":     "gflownet/results/ppo_20k.pkl.gz",
}

COLORS = {
    "FlowNet": "#2196F3",   # blue
    "MARS":    "#4CAF50",   # green
    "MCMC":    "#FF9800",   # orange
    "PPO":     "#E91E63",   # pink
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def load(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)

def end_states_for(horizon, ndim):
    all_int_states = np.int32(
        list(itertools.product(*[list(range(horizon))] * ndim))
    )
    def _has_parents(s, h):
        for i in range(ndim):
            if s[i] > 0:
                sp = s.copy(); sp[i] -= 1
                if sp.max() != h - 1:
                    return True
        return False
    mask = np.array([_has_parents(s, horizon) or s.sum() == 0 for s in all_int_states])
    return list(map(tuple, all_int_states[mask]))

def build_grids(data, end_states):
    horizon = data["args"].horizon
    true_grid = np.zeros((horizon, horizon))
    for (r, c), prob in zip(end_states, data["true_d"]):
        true_grid[r, c] = prob

    count_grid = np.zeros((horizon, horizon))
    for r, c in data["visited"]:
        count_grid[int(r), int(c)] += 1
    learned_grid = count_grid / count_grid.sum()
    return true_grid, learned_grid

def metric_arrays(data):
    edl = data["emp_dist_loss"]
    steps   = np.arange(len(edl)) * 100
    l1_vals = np.array([x[0] for x in edl])
    kl_vals = np.array([x[1] for x in edl], dtype=float)
    return steps, l1_vals, kl_vals

# ── Load all ──────────────────────────────────────────────────────────────────
all_data = {}
for name, path in RESULTS.items():
    try:
        all_data[name] = load(path)
        print(f"  Loaded {name} from {path}")
    except FileNotFoundError:
        print(f"  WARNING: {path} not found, skipping {name}")

if not all_data:
    sys.exit("No result files found.")

# Use the first loaded run's env params (all should be identical)
ref = next(iter(all_data.values()))
horizon   = ref["args"].horizon
ndim      = ref["args"].ndim
n_steps   = ref["args"].n_train_steps
func      = ref["args"].func
end_states = end_states_for(horizon, ndim)

# Pre-compute grids and metrics for each method
grids   = {}   # name -> (true_grid, learned_grid)
metrics = {}   # name -> (steps, l1, kl)
for name, data in all_data.items():
    grids[name]   = build_grids(data, end_states)
    metrics[name] = metric_arrays(data)

true_grid = grids[next(iter(grids))][0]   # same for all methods

# ═════════════════════════════════════════════════════════════════════════════
# Figure 1 – Training curves (L1 and KL for all methods)
# ═════════════════════════════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(
    f"Method comparison  ·  {n_steps:,} steps  ·  {horizon}×{horizon} grid  ·  func={func}",
    fontsize=13, fontweight="bold",
)

for name, (steps, l1, kl) in metrics.items():
    c = COLORS[name]
    kl_ok = np.isfinite(kl)

    ax1.plot(steps, l1, color=c, linewidth=1.8, label=f"{name}  (final: {l1[-1]:.2e})")
    ax2.plot(steps[kl_ok], kl[kl_ok], color=c, linewidth=1.8,
             label=f"{name}  (final: {kl[kl_ok][-1]:.2e})")

ax1.set_yscale("log")
ax1.set_xlabel("Training step")
ax1.set_ylabel("L1 distance (log scale)")
ax1.set_title("L1 Distance to true distribution  ↓ better")
ax1.legend(fontsize=9)
ax1.grid(True, which="both", alpha=0.3)

ax2.axhline(0, color="gray", linestyle=":", linewidth=1)
ax2.set_xlabel("Training step")
ax2.set_ylabel("KL divergence")
ax2.set_title("KL Divergence  p* · log(p*/p̂)  →  0")
ax2.legend(fontsize=9)
ax2.grid(True, which="both", alpha=0.3)

fig.tight_layout()
fig.savefig("gflownet/comparison_curves.png", dpi=150, bbox_inches="tight")
print("Saved: gflownet/comparison_curves.png")

# ═════════════════════════════════════════════════════════════════════════════
# Figure 2 – Learned distribution heatmaps (one column per method + true)
# ═════════════════════════════════════════════════════════════════════════════
n_methods = len(all_data)
fig, axes = plt.subplots(1, n_methods + 1, figsize=(5 * (n_methods + 1), 4.5))
fig.suptitle(
    f"Learned terminal-state distributions  ·  {horizon}×{horizon} grid  ·  func={func}",
    fontsize=13, fontweight="bold",
)

all_learned = [grids[n][1] for n in all_data]
shared_max  = max(true_grid.max(), max(g.max() for g in all_learned))
norm  = mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=shared_max)
cmap  = "hot"
ticks = np.arange(horizon)

# True distribution (leftmost)
ax = axes[0]
im = ax.imshow(true_grid, cmap=cmap, norm=norm, origin="lower")
ax.set_title("True  p*(x)", fontweight="bold")
ax.set_xlabel("x₁"); ax.set_ylabel("x₀")
ax.set_xticks(ticks); ax.set_yticks(ticks)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

for ax, (name, (_, learned)) in zip(axes[1:], grids.items()):
    _, l1, _ = metrics[name]
    n_vis    = len(all_data[name]["visited"])
    im = ax.imshow(learned, cmap=cmap, norm=norm, origin="lower")
    ax.set_title(f"{name}\nL1={l1[-1]:.2e}  n={n_vis:,}")
    ax.set_xlabel("x₁"); ax.set_ylabel("x₀")
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.tight_layout()
fig.savefig("gflownet/comparison_heatmaps.png", dpi=150, bbox_inches="tight")
print("Saved: gflownet/comparison_heatmaps.png")

# ═════════════════════════════════════════════════════════════════════════════
# Figure 3 – Absolute error maps  |p̂ − p*|
# ═════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 4.5))
fig.suptitle(
    f"Absolute error  |p̂(x) − p*(x)|  per method",
    fontsize=13, fontweight="bold",
)

all_errs   = [np.abs(grids[n][1] - true_grid) for n in all_data]
err_max    = max(e.max() for e in all_errs)

if n_methods == 1:
    axes = [axes]

for ax, (name, err) in zip(axes, zip(all_data.keys(), all_errs)):
    _, l1, _ = metrics[name]
    im = ax.imshow(err, cmap="RdBu_r", origin="lower", vmin=0, vmax=err_max)
    ax.set_title(f"{name}  ·  mean L1={l1[-1]:.2e}")
    ax.set_xlabel("x₁"); ax.set_ylabel("x₀")
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.tight_layout()
fig.savefig("gflownet/comparison_error_maps.png", dpi=150, bbox_inches="tight")
print("Saved: gflownet/comparison_error_maps.png")

# ═════════════════════════════════════════════════════════════════════════════
# Console summary table
# ═════════════════════════════════════════════════════════════════════════════
print()
print(f"{'Method':<12} {'Final L1':>12} {'Final KL':>14} {'Unique states':>15} {'Total visits':>14}")
print("─" * 70)
for name, data in all_data.items():
    steps, l1, kl = metrics[name]
    kl_ok = np.isfinite(kl)
    unique = len(np.unique(data["visited"], axis=0))
    total  = len(data["visited"])
    print(f"{name:<12} {l1[-1]:>12.5f} {kl[kl_ok][-1] if kl_ok.any() else float('nan'):>14.5f} "
          f"{unique:>13}/{horizon**ndim} {total:>14,}")
