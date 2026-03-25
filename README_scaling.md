# Section 5 — Finite-Size Scaling Analysis (Exploratory)

**File:** `scaling.py`

---

## Prerequisites

**This analysis is the last step in the Validation Roadmap (README.md) and should not be run or interpreted until all earlier stages have been completed successfully.** Those stages are:

1. Unit-tested Ising physics utilities (energy, magnetisation, reward)
2. Exact enumeration at L=3 or L=4 providing unambiguous reference values
3. MCMC validated against those exact results
4. GFlowNet validated against those exact results
5. Spot-checks at selected temperatures for L=8
6. Full L=8 temperature sweep with GFlowNet–MCMC comparison

If any of these stages reveal significant problems, FSS results are uninterpretable — the analysis extracts subtle power-law scaling from observable peaks, which is far more sensitive to sampling error and undertraining than bulk observables like mean magnetisation. A model that gets |M| roughly right could still produce meaningless scaling exponents.

**None of these prerequisite stages have been completed.** Until they are, treat everything below as describing intended analysis, not established results.

---

## Theory

The physics of finite-size scaling is well-established and summarised here for reference. The question of whether our GFlowNet implementation produces samples accurate enough to recover these scaling laws is entirely open.

### 5.1  Why Finite-Size Effects Matter

Real computations use finite lattices (L × L). The true Ising phase transition at Tc is a property of the infinite system (L → ∞). For finite L:

- The transition is rounded and shifted
- Observables have finite peaks rather than divergences
- The pseudo-critical temperature T*(L) at which χ peaks differs from Tc

Finite-size scaling (FSS) theory describes *how* these quantities are expected to scale with L in the vicinity of a second-order phase transition, providing a framework to:
1. Extrapolate T*(L) → Tc as L → ∞
2. Check whether the scaling exponents are consistent with the 2D Ising universality class
3. Probe whether a sampler captures the structure of the distribution near criticality — a more demanding test than reproducing bulk observables far from Tc

### 5.2  Scaling of the Susceptibility Peak

Near Tc the correlation length ξ diverges as ξ ~ |T − Tc|^{−ν}. For an L × L system, ξ saturates at ~L, so the effective reduced temperature scales as ~ L^{1/ν}. The peak susceptibility is expected to scale as:

```
χ_max(L) ~ L^{γ/ν}
```

For the **2D Ising model** (Onsager universality class):

```
ν = 1,  γ = 7/4  →  γ/ν = 7/4 = 1.75
```

In a traditional simulation study with well-validated MCMC, a log-log plot of χ_max vs L yields a slope near 1.75. Whether GFlowNet samples are accurate enough to reproduce this scaling is what we would like to test — but the test is only informative if we first know the samples are reasonable at each individual L (hence the prerequisites above).

With only four lattice sizes (L = 6, 8, 10, 12), a two-parameter linear fit in log-log space has very limited statistical power. A slope near 1.75 would be consistent with correct scaling but far from conclusive; a slope far from 1.75 could indicate sampling error, undertraining, or genuine failure to capture critical physics, and distinguishing these would require additional investigation.

### 5.3  Scaling of the Pseudo-Critical Temperature

The pseudo-critical temperature (peak location) is expected to shift as:

```
T*(L) = Tc + a · L^{−1/ν} = Tc + a / L        (since ν = 1)
```

A plot of T*(L) vs 1/L should be approximately linear, with the y-intercept extrapolating to Tc (at 1/L → 0). With four data points and a coarse temperature grid (Δ=0.05), the T* estimates are limited by grid resolution — the true peak could fall between grid points, introducing discretisation error of up to ~0.025 in each T* value. The extrapolation therefore carries significant uncertainty.

### 5.4  What FSS Results Could Tell Us (And What They Cannot)

**If prerequisites are met and FSS yields exponents near the known values:** this would provide additional evidence — beyond bulk observable agreement — that the GFlowNet approximation captures enough of the Boltzmann distribution's structure near criticality to reproduce universal scaling. It would not constitute proof of distributional correctness, but it would be a meaningful positive signal.

**If prerequisites are met but FSS exponents are inconsistent:** this could indicate that the GFlowNet approximation degrades near Tc, where the distribution is broadest and hardest to fit. This would be a useful negative result — it would identify a regime where the model needs improvement (more training steps, larger network, or different architecture).

**If prerequisites have not been met:** FSS numbers are uninterpretable. The analysis involves taking peaks of noisy χ curves and fitting a power law through four points. Sampling errors, mode-dropping, or undertraining could produce any slope, including one that happens to be near 1.75 by coincidence. There is no way to distinguish a correct result from a lucky artifact without prior validation.

### 5.5  Sensitivity to Sampling Quality

FSS is more sensitive to sampling quality than bulk observables because:

- **χ is a variance-based estimator.** Small errors in the sampled distribution are amplified when computing Var(|M|). A model that gets ⟨|M|⟩ approximately right could still get χ substantially wrong.
- **The peak value χ_max is a single number extracted from a noisy curve.** With n_eval = 200 samples per temperature point, the χ(T) curve has considerable statistical noise, and the peak location and height are sensitive to this noise.
- **Scaling exponents are extracted from a fit across lattice sizes.** Each L has its own independently trained model with its own convergence properties. Systematic undertraining at larger L (where the state space is exponentially larger) could introduce L-dependent bias that distorts the scaling fit.

### 5.6  Practical Lattice Sizes

| L | N = L² | Comment |
|---|---|---|
| 6 | 36 | Very fast; large finite-size effects |
| 8 | 64 | Default size used in main experiment |
| 10 | 100 | ~2× slower per step than L=8 |
| 12 | 144 | ~4× slower; may need more training steps |

The FSS analysis uses all four sizes. For each L, only the critical region T ∈ [1.8, 2.85] is swept with fine grid Δ = 0.05 to locate the peak.

---

## Practical — What `scaling.py` Does

### Run order

```
python scaling.py
```

This is the most compute-intensive script. Caches results per L in `results/scaling_L{L}.npz` so you can interrupt and resume.

### Step-by-step

| Step | Code action |
|---|---|
| Loop over lattice sizes | `for L in [6, 8, 10, 12]` |
| Check cache | Load `results/scaling_L{L}.npz` if it exists |
| Temperature sweep (fine grid) | `for T in T_FINE` (T ∈ [1.8, 2.85], Δ=0.05) |
| Train GFlowNet | `train_gflownet(L, T, n_steps=300+100*(L-6), ...)` |
| Evaluate | `evaluate_gflownet(model, L, T, n_samples=200)` |
| Save per-L results | `np.savez(f"results/scaling_L{L}.npz", ...)` |
| Extract peak info | `T_peak = T_arr[np.argmax(chi_arr)]` for each L |
| Save summary | `np.savez("results/scaling_summary.npz", L, chi_max, T_peak)` |
| Generate plots | `plot_chi_all()`, `plot_chi_max_vs_L()`, `plot_T_peak_vs_invL()` |

### Adaptive training steps

```python
n_steps = 300 + 100 * (L - 6)
```

Larger lattices need more steps to converge. This gives:

| L | n_steps |
|---|---|
| 6 | 300 |
| 8 | 500 |
| 10 | 700 |
| 12 | 900 |

Whether these step counts are sufficient for each lattice size has not been validated. The state space grows as 2^{L²}, so larger lattices are exponentially harder to cover. Convergence should be checked by inspecting loss curves, and ideally by comparing GFlowNet observables at each L against an independent reference before using them in a scaling fit.

### Plotting functions

| Function | Output file | What it shows |
|---|---|---|
| `plot_chi_all()` | `09_scaling_chi.png` | χ(T) curves for all L overlaid; peaks expected to sharpen with increasing L |
| `plot_chi_max_vs_L()` | `10_scaling_peak_vs_L.png` | Log-log plot of χ_max vs L; fit slope to compare with known γ/ν = 1.75 |
| `plot_T_peak_vs_invL()` | `11_scaling_T_peak_vs_invL.png` | T*(L) vs 1/L; y-intercept extrapolation toward Tc |

### Reading the results

```python
d = np.load("results/scaling_summary.npz")
print(d["L"], d["chi_max"], d["T_peak"])

# Fit exponent
log_L   = np.log(d["L"])
log_chi = np.log(d["chi_max"])
slope, _ = np.polyfit(log_L, log_chi, 1)
print(f"Measured γ/ν = {slope:.3f}  (known value: 1.75)")
```

With only 4 data points, the fitted slope has substantial uncertainty. A confidence interval (or at minimum the fit residuals) should be reported alongside the point estimate. A slope near 1.75 from 4 points is suggestive but not strong evidence.

### Caching behaviour

If `results/scaling_L{L}.npz` already exists, the script loads it and skips training for that L. This means:
- You can run L=6, 8 first, then add L=10, 12 later
- Re-running the script only regenerates plots

To force re-training a specific size, delete the corresponding `.npz` file.
