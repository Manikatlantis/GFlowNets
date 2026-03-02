"""
Visualise training results from a GFNOrg/gflownet grid run.

Usage:
    python plot_results.py [path/to/results.pkl.gz]

Outputs:
    training_curves.png       – L1 distance and KL divergence over steps
    distribution_heatmaps.png – learned vs. true distribution + error map
"""
import gzip
import itertools
import pickle
import sys

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# ── Load ────────────────────────────────────────────────────────────────────
path = sys.argv[1] if len(sys.argv) > 1 else "results/flownet_20k.pkl.gz"
with gzip.open(path, "rb") as f:
    data = pickle.load(f)

horizon  = data["args"].horizon        # 8
ndim     = data["args"].ndim           # 2
n_steps  = data["args"].n_train_steps  # 20000
func     = data["args"].func           # "corners"

emp_dist_loss = data["emp_dist_loss"]  # list[(L1, KL)], one per 100 steps
true_d        = data["true_d"]         # (63,) normalised reward density
visited       = data["visited"]        # (N, 2) int8 terminal states

# ── Reconstruct end_states ordering (mirrors env.true_density()) ─────────────
# All 8×8 states except (7,7): that state's only parents are themselves
# terminal, so the environment excludes it from the density.
all_int_states = np.int32(
    list(itertools.product(*[list(range(horizon))] * ndim))
)

def _has_parents(s, h):
    for i in range(ndim):
        if s[i] > 0:
            sp = s.copy()
            sp[i] -= 1
            if sp.max() != h - 1:  # skip terminal parents
                return True
    return False

state_mask = np.array(
    [_has_parents(s, horizon) or s.sum() == 0 for s in all_int_states]
)
end_states = list(map(tuple, all_int_states[state_mask]))  # 63 states

# ── True distribution on 8×8 grid ───────────────────────────────────────────
true_grid = np.zeros((horizon, horizon))
for (r, c), prob in zip(end_states, true_d):
    true_grid[r, c] = prob

# ── Learned distribution on 8×8 grid ────────────────────────────────────────
count_grid = np.zeros((horizon, horizon))
for r, c in visited:
    count_grid[int(r), int(c)] += 1
learned_grid = count_grid / count_grid.sum()

# ── Metric arrays ────────────────────────────────────────────────────────────
steps    = np.arange(len(emp_dist_loss)) * 100
l1_vals  = np.array([x[0] for x in emp_dist_loss])
kl_vals  = np.array([x[1] for x in emp_dist_loss], dtype=float)
kl_ok    = np.isfinite(kl_vals)

# ============================================================
# Figure 1 – Training curves
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle(
    f"GFlowNet training  ·  {n_steps:,} steps  ·  horizon={horizon}  ·  func={func}",
    fontsize=12, fontweight="bold",
)

# L1 distance
ax1.plot(steps, l1_vals, color="#2196F3", linewidth=1.5)
ax1.set_yscale("log")
ax1.set_xlabel("Training step")
ax1.set_ylabel("L1 distance")
ax1.set_title("L1 Distance to true distribution")
ax1.axhline(l1_vals[-1], color="#F44336", linestyle="--", linewidth=1,
            label=f"Final: {l1_vals[-1]:.2e}")
ax1.legend()
ax1.grid(True, which="both", alpha=0.3)

# KL divergence (finite values only; first few steps are -inf)
ax2.plot(steps[kl_ok], kl_vals[kl_ok], color="#4CAF50", linewidth=1.5)
ax2.axhline(0, color="gray", linestyle=":", linewidth=1)
ax2.axhline(kl_vals[kl_ok][-1], color="#F44336", linestyle="--", linewidth=1,
            label=f"Final: {kl_vals[kl_ok][-1]:.2e}")
ax2.set_xlabel("Training step")
ax2.set_ylabel("KL divergence")
ax2.set_title("KL Divergence  p* · log(p* / p̂)  →  0")
ax2.legend()
ax2.grid(True, which="both", alpha=0.3)

fig.tight_layout()
fig.savefig("training_curves.png", dpi=150, bbox_inches="tight")
print("Saved: training_curves.png")

# ============================================================
# Figure 2 – Heatmaps
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(
    f"Terminal-state distributions  ·  {horizon}×{horizon} grid  ·  func={func}",
    fontsize=12, fontweight="bold",
)

shared_max = max(true_grid.max(), learned_grid.max())
norm  = mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=shared_max)
cmap  = "hot"
ticks = np.arange(horizon)

# True distribution
ax = axes[0]
im = ax.imshow(true_grid, cmap=cmap, norm=norm, origin="lower")
ax.set_title("True  p*(x) ∝ R(x)")
ax.set_xlabel("x₁"); ax.set_ylabel("x₀")
ax.set_xticks(ticks); ax.set_yticks(ticks)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Learned distribution
ax = axes[1]
im = ax.imshow(learned_grid, cmap=cmap, norm=norm, origin="lower")
ax.set_title(f"Learned  p̂(x)  ({len(visited):,} samples)")
ax.set_xlabel("x₁"); ax.set_ylabel("x₀")
ax.set_xticks(ticks); ax.set_yticks(ticks)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Absolute error
err_grid = np.abs(learned_grid - true_grid)
ax = axes[2]
im = ax.imshow(err_grid, cmap="RdBu_r", origin="lower",
               vmin=0, vmax=err_grid.max())
ax.set_title(f"|p̂ − p*|   (mean L1 = {l1_vals[-1]:.2e})")
ax.set_xlabel("x₁"); ax.set_ylabel("x₀")
ax.set_xticks(ticks); ax.set_yticks(ticks)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.tight_layout()
fig.savefig("distribution_heatmaps.png", dpi=150, bbox_inches="tight")
print("Saved: distribution_heatmaps.png")

# ── Console summary ──────────────────────────────────────────────────────────
print()
print("── Summary ─────────────────────────────────────────────")
print(f"  L1   start → end : {l1_vals[0]:.5f} → {l1_vals[-1]:.5f}")
print(f"  KL   first finite: {kl_vals[kl_ok][0]:.5f}  →  {kl_vals[kl_ok][-1]:.5f}")
print(f"  Unique states visited : {len(np.unique(visited, axis=0))} / {horizon**ndim}")
print(f"  Total terminal visits : {len(visited):,}")
print()
print("  Top-5 most-visited states:")
counts = {}
for r, c in visited:
    k = (int(r), int(c))
    counts[k] = counts.get(k, 0) + 1
for state, n in sorted(counts.items(), key=lambda x: -x[1])[:5]:
    print(f"    {state}  {n:7,} visits  ({100*n/len(visited):.2f}%)")
