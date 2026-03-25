# Section 4 — Visualisation & Plots

**File:** `plot_results.py`

---

## Theory

### 4.1  What Each Plot Reveals

#### Magnetisation |M| vs T

The order parameter of the Ising model. In the thermodynamic limit:

```
|M| = { (1 − sinh(2/T)^{−4})^{1/8}    T < Tc   (Onsager)
       { 0                              T ≥ Tc
```

For finite L, the transition is smoothed but a drop near Tc should still be visible. A GFlowNet that approximates the Boltzmann distribution well would be expected to reproduce the qualitative shape of this curve.

#### Energy per site E/N vs T

The mean energy is a continuous function of T, but its slope (the specific heat) has a peak at Tc. The energy curve shows an inflection point rather than a discontinuity (second-order transition).

#### Magnetic Susceptibility χ vs T

```
χ = N · Var(|M|) / T
```

For an infinite system χ diverges logarithmically at Tc (2D Ising universality class). For finite L, χ has a finite peak at a pseudo-critical temperature T*(L) slightly shifted from Tc. **This is the primary signature of the phase transition in finite systems.**

Note: χ is estimated from sample variance, making it sensitive to both sample size and sample quality. Small evaluation sets (N=200) may produce noisy χ estimates.

#### Specific Heat Cᵥ vs T

```
Cᵥ = Var(E) / (T² · N)
```

Also expected to peak near Tc. Like χ, this is a variance-based estimator and can be noisy with limited samples.

#### Learned log_Z vs T

The GFlowNet's learnable log_Z parameter is intended to approximate log Z(T), the log partition function. A monotonically increasing log_Z with T is physically expected — higher T corresponds to a broader distribution and thus larger Z. However, the accuracy of this estimate depends on how well the policy has converged overall.

#### GFlowNet vs MCMC Comparison

Overlaying both methods' observables is the main comparison plot. Qualitative consistency between the two methods would be encouraging, but agreement between two approximate methods does not constitute proof of correctness for either. Systematic deviations could indicate GFlowNet undertraining, MCMC thermalisation issues, or both.

#### Sample Spin Configurations

Visual inspection of the three regimes:
- **T << Tc**: expect large monochromatic domains (one spin dominates)
- **T ≈ Tc**: expect cluster structures at multiple scales
- **T >> Tc**: expect salt-and-pepper random pattern, no spatial order

These are qualitative checks — they can reveal obvious failures but cannot confirm distributional accuracy.

#### Training Loss Profile

Final TB loss per temperature. Higher loss near Tc may be expected — the Boltzmann distribution is broadest and potentially hardest to fit. This can suggest where additional training steps might help, but low loss alone does not guarantee distributional accuracy (see Section 2.4).

---

### 4.2  Dark Theme Aesthetic

The dark background (bg="#0a0a0f") minimises eye strain and renders well in presentation contexts. Key colour assignments:
- Cyan `#00d4ff` — GFlowNet results
- Pink `#ff6b9d` — MCMC results (classical baseline)
- Yellow `#ffd166` — accent / log_Z / loss
- Red `#ff4d6d` — Tc marker line

---

## Practical — What `plot_results.py` Does

### Run order

```
python plot_results.py
```

Must run **after** `run_experiment.py` and `mcmc_baseline.py` (needs `results/*.npz`).
Plot 07 (`07_sample_configs.png`) trains small quick models on-the-fly.

### Functions

| Function | Output file | Needs |
|---|---|---|
| `plot_magnetization()` | `01_magnetization.png` | gfn, mcmc |
| `plot_energy()` | `02_energy.png` | gfn, mcmc |
| `plot_susceptibility()` | `03_susceptibility.png` | gfn, mcmc |
| `plot_specific_heat()` | `04_specific_heat.png` | gfn, mcmc |
| `plot_log_Z()` | `05_log_Z.png` | gfn only |
| `plot_comparison()` | `06_comparison.png` | gfn + mcmc (side-by-side) |
| `plot_loss()` | `08_loss_profile.png` | gfn only |
| `plot_sample_configs()` | `07_sample_configs.png` | trains 3 quick models |

### Helper utilities

| Item | Role |
|---|---|
| `BG, PANEL, TEXT, GRID, C_GFN, C_MCMC` | Dark theme colour constants |
| `plt.rcParams.update(...)` | Apply theme globally to all plots |
| `vline_tc(ax)` | Draw dashed red vertical line at Tc = 2.269 on any axis |
| `savefig(fig, name)` | Save to `results/{name}` at 150 dpi and close figure |
| `load(path)` | Load `.npz` file, print warning and return None if missing |

### Missing data handling

If `gflownet_sweep.npz` or `mcmc_sweep.npz` doesn't exist yet, `load()` returns `None` and each plot function skips gracefully. You can generate plots for whichever results exist so far.

### Matplotlib backend

Uses `matplotlib.use("Agg")` — renders to file without opening a display window. Remove this line if you want interactive plots in a Jupyter notebook.
