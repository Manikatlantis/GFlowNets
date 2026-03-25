"""
validate_gflownet_small.py
--------------------------
Validate the GFlowNet sampler against exact enumeration on a small
tractable system (L=4, 2^16 = 65,536 configurations).

This is Step 4 of the Validation Roadmap (see README.md) and should be
run AFTER validate_mcmc_small.py has passed.  If the GFlowNet cannot
reproduce exact observables at L=4, there is no justification for
trusting its output at larger lattice sizes.

We compare:
  - mean energy per site  (E/N)
  - mean signed magnetisation  (⟨M⟩ — should be ~0 by Z₂ symmetry,
    but the GFlowNet may break this symmetry due to finite training)
  - mean absolute magnetisation  (⟨|M|⟩)
  - susceptibility  (χ_abs — the absolute-magnetisation variant used
    throughout this repo)
  - specific heat  (Cᵥ)
  - log partition function  (log Z — GFlowNet learns this as a parameter)

Usage:
    python3 validate_gflownet_small.py
"""

import numpy as np
import torch
from ising_gflownet import train_gflownet, evaluate_gflownet
from exact_ising import exact_observables


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Hyperparameters ──────────────────────────────────────────────────────────
# Moderate settings for L=4: the state space is small (2^16), so the
# GFlowNet should be able to learn a reasonable approximation with
# modest training.  These are still exploratory — if validation fails,
# increasing n_steps or n_eval is the first thing to try.
L          = 4
N_STEPS    = 2000    # more than the L=8 sweep default (300) to give the
                     # model a fair chance to converge on this small system
BATCH_SIZE = 16
HIDDEN_DIM = 128
LR         = 1e-3
N_EVAL     = 1000    # more samples than the L=8 sweep to reduce noise
                     # on variance-based estimators (χ, Cᵥ)


def train_and_evaluate(T):
    """
    Train a GFlowNet at (L, T) and return evaluation metrics plus
    signed magnetisation computed from the raw sampled configurations.
    """
    model, losses = train_gflownet(
        L=L, T=T,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        hidden_dim=HIDDEN_DIM,
        lr=LR,
        device=DEVICE,
        verbose=False,
    )

    metrics = evaluate_gflownet(model, L, T, n_samples=N_EVAL, device=DEVICE)

    # evaluate_gflownet returns |M| (absolute magnetisation).
    # Compute signed magnetisation from the raw configs it also returns.
    configs = metrics["configs"]                         # shape (N_EVAL, L*L)
    mag_signed = np.mean(configs, axis=1)                # M per config
    mag_abs    = np.abs(mag_signed)

    metrics["mean_mag_signed"] = float(np.mean(mag_signed))
    metrics["mean_mag_abs"]    = float(np.mean(mag_abs))
    metrics["final_loss"]      = float(losses[-1])

    return metrics


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    temps = [1.0, 2.269, 4.0]

    print(f"GFlowNet vs Exact Enumeration — L={L}  ({2**(L*L):,} configs)")
    print(f"Training: n_steps={N_STEPS}, batch_size={BATCH_SIZE}, "
          f"hidden_dim={HIDDEN_DIM}, lr={LR}")
    print(f"Evaluation: n_eval={N_EVAL}")
    print(f"Device: {DEVICE}")
    print()

    # Observables to compare.  Each entry: (label, exact_key, gfn_key)
    #
    # Note on χ: evaluate_gflownet returns "chi" computed as
    # N·Var(|M|)/T — the absolute-magnetisation susceptibility.  We
    # compare it to exact["chi_abs"], which uses the same convention.
    # See exact_ising.py for discussion of chi_signed vs chi_abs.
    fields = [
        ("E/N      ", "mean_energy",     "mean_energy"),
        ("⟨M⟩      ", "mean_mag_signed", "mean_mag_signed"),
        ("⟨|M|⟩    ", "mean_mag_abs",    "mean_mag_abs"),
        ("χ (|M|)  ", "chi_abs",         "chi"),
        ("Cᵥ       ", "cv",             "cv"),
    ]

    all_pass = True
    all_results = []

    for T in temps:
        print(f"── T = {T:.3f} {'─' * 56}")
        print(f"  Training GFlowNet ({N_STEPS} steps) …")

        exact = exact_observables(L, T)
        gfn   = train_and_evaluate(T)

        print(f"  Final TB loss: {gfn['final_loss']:.4f}")
        print(f"  log Z — exact: {exact['log_Z']:.4f}  "
              f"GFlowNet: {gfn['log_Z']:.4f}  "
              f"|Δ|: {abs(exact['log_Z'] - gfn['log_Z']):.4f}")
        print()

        print(f"  {'Observable':<12s}  {'Exact':>12s}  {'GFlowNet':>12s}  "
              f"{'|Δ|':>10s}  {'|Δ|/Exact':>10s}")

        for label, ek, gk in fields:
            e_val = exact[ek]
            g_val = gfn[gk]
            diff  = abs(e_val - g_val)

            if abs(e_val) > 1e-10:
                rel = diff / abs(e_val)
                rel_str = f"{rel:.4f}"
            else:
                rel_str = "   n/a"
                rel = 0.0

            print(f"  {label}  {e_val:12.5f}  {g_val:12.5f}  "
                  f"{diff:10.5f}  {rel_str:>10s}")

            # Threshold logic (same structure as validate_mcmc_small.py).
            #
            # These are pragmatic screening thresholds for an exploratory
            # validation gate — passing them is a minimum sanity check,
            # not evidence of distributional correctness.  A model that
            # clears these bars could still have significant errors in
            # regions of configuration space not well captured by bulk
            # observable averages.
            #
            # Signed mag: GFlowNet may break Z₂ symmetry because it
            # builds configs in a fixed order and has no reason to learn
            # the sign-flip invariance.  Large |⟨M⟩| is informative but
            # not necessarily a failure — flag it for awareness only.
            is_signed_mag = (ek == "mean_mag_signed")

            if is_signed_mag and abs(e_val) <= 1e-10:
                if diff > 0.05:
                    print(f"    (note: GFlowNet ⟨M⟩ ≠ 0 — may reflect symmetry breaking "
                          f"in the learned policy)")
            elif abs(e_val) > 0.05 and rel > 0.15:
                # 15% threshold — slightly looser than MCMC validation
                # because the GFlowNet is an approximate learned sampler,
                # not an asymptotically exact algorithm.
                print(f"    ⚠  >15% relative error")
                all_pass = False
            elif abs(e_val) <= 0.05 and diff > 0.05:
                print(f"    ⚠  large absolute error on small quantity")
                all_pass = False

        print()

        all_results.append({
            "T": T,
            "exact": exact,
            "gfn": {k: gfn[k] for k in gfn if k != "configs"},
        })

    # ── Save ──────────────────────────────────────────────────────────────────
    out = {
        "L": L, "n_steps": N_STEPS, "n_eval": N_EVAL,
        "temperatures": np.array(temps),
    }
    for i, r in enumerate(all_results):
        prefix = f"T{i}"
        out[f"{prefix}_T"] = r["T"]
        for k, v in r["exact"].items():
            out[f"{prefix}_exact_{k}"] = v
        for k, v in r["gfn"].items():
            out[f"{prefix}_gfn_{k}"] = v

    out_path = "results/validate_gflownet_L4.npz"
    np.savez(out_path, **out)
    print(f"Saved → {out_path}")
    print()

    # ── Summary ───────────────────────────────────────────────────────────────
    print("=" * 72)
    if all_pass:
        print("PASS — GFlowNet agrees with exact enumeration within tolerances.")
        print("This provides initial evidence that the GFlowNet can learn a")
        print("reasonable approximation to the Boltzmann distribution at L=4.")
        print("Proceed to Step 5: spot-check at selected temperatures for L=8.")
    else:
        print("WARN — Some observables differ beyond tolerance.")
        print("The GFlowNet may need more training steps, a larger network,")
        print("or a lower learning rate to converge at this lattice size.")
        print("Do not proceed to larger-L experiments until this passes.")
    print("=" * 72)
