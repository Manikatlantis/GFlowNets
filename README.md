# GFlowNet × Ising Model — Phase Transition Detection

**Course project for PHYS 487 (Prof. Rahul Kulkarni) — UMass Boston**

Exploring the use of Generative Flow Networks (GFlowNets) to approximate the 2D Ising model's Boltzmann distribution and attempt to detect the ferromagnetic phase transition near the critical temperature Tc ≈ 2.269.

---

## What This Does

A GFlowNet is trained to generate spin configurations one site at a time, with the goal of sampling configurations with probability approximately proportional to their Boltzmann weight exp(−H/kT). By training a separate network at each temperature and measuring thermodynamic observables (magnetisation, susceptibility, specific heat), we look for signatures of the phase transition. Results are compared against a Metropolis-Hastings MCMC baseline.

---

## Current Status / Limitations

- **No results yet.** The code has been written but no experiments have been run. All claims below describe intended behaviour, not validated outcomes.
- **No exact enumeration benchmark.** For L=8 (2⁶⁴ states), exact enumeration is infeasible. We have no ground truth distribution to compare against directly.
- **MCMC is a baseline, not ground truth.** Our MCMC implementation is a reference method with its own finite-sample and autocorrelation limitations. Agreement with MCMC is encouraging but does not constitute proof of correctness.
- **Low TB loss ≠ correct distribution.** The Trajectory Balance loss reaching a small value is a necessary but not sufficient condition for accurate Boltzmann sampling. The network's limited capacity and finite training may leave systematic errors undetected by the loss alone.
- **Finite-size scaling is exploratory.** The FSS analysis (scaling.py) is meaningful only if earlier validation stages (observable comparison, qualitative checks) are first passed. FSS results from a poorly trained model would be uninterpretable.
- **Small lattice sizes.** L=8 is convenient for fast iteration but subject to significant finite-size effects. Results should not be over-interpreted as representative of the thermodynamic limit.

---

## File Structure

```
ising-gflownet/
├── ising_gflownet.py       Core: Ising physics + GFlowNet policy + trainer
├── run_experiment.py        Temperature sweep (GFlowNet)
├── mcmc_baseline.py         Metropolis MCMC baseline
├── plot_results.py          All plots
├── scaling.py               Finite-size scaling analysis (exploratory)
│
├── README.md                This file
├── README_core.md           Theory + implementation: ising_gflownet.py
├── README_experiment.md     Theory + implementation: run_experiment.py
├── README_mcmc.md           Theory + implementation: mcmc_baseline.py
├── README_plots.md          Theory + implementation: plot_results.py
├── README_scaling.md        Theory + implementation: scaling.py
│
└── results/
    ├── gflownet_sweep.npz
    ├── mcmc_sweep.npz
    ├── scaling_L*.npz
    └── *.png
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install torch numpy matplotlib tqdm

# 2. Run GFlowNet temperature sweep (~10-30 min on CPU for L=8)
python run_experiment.py

# 3. Run MCMC baseline (~5-15 min on CPU)
python mcmc_baseline.py

# 4. Generate all plots
python plot_results.py

# 5. (Exploratory) Finite-size scaling
python scaling.py
```

GPU is used automatically if available (`torch.cuda.is_available()`).

**Note:** The scripts above are prototype experiments — their outputs should be interpreted alongside the Validation Roadmap below, which describes the intended sequence of checks needed before trusting any results.

---

## Validation Roadmap

The following is the intended order of validation for this project. None of these steps have been completed yet. Each step builds on the previous ones — later steps are only meaningful if earlier ones pass.

**Step 1 — Verify Ising physics utilities.**
Unit-test `energy()`, `magnetization()`, and `boltzmann_log_reward()` on hand-constructed configurations with known answers (e.g., all-up, checkerboard). This confirms the Hamiltonian and periodic boundary conditions are implemented correctly before anything else runs.

**Step 2 — Add exact enumeration for tiny lattices.**
For L=3 or L=4 (512 or 65,536 states), enumerate all configurations, compute the exact Boltzmann distribution P(x) at several temperatures, and derive exact values of |M|, χ, Cᵥ, and log Z. This provides an unambiguous reference that neither MCMC nor GFlowNet can substitute for.

**Step 3 — Validate MCMC against exact small-system results.**
Run `mcmc_baseline.py` at L=3 or L=4 and compare observable estimates to the exact values from Step 2. This checks that our MCMC implementation (thermalisation, thinning, warm start) is producing correct samples before we rely on it as a baseline at larger sizes.

**Step 4 — Validate GFlowNet against exact small-system results.**
Train the GFlowNet at L=3 or L=4 and compare its sampled distribution and observable estimates to the exact values. This is the most direct test of whether the GFlowNet is learning the Boltzmann distribution — if it fails here, no larger-scale experiment can be trusted.

**Step 5 — Run selected-temperature medium-size experiments.**
Pick a few representative temperatures (one well below Tc, one near Tc, one well above) at L=8 and compare GFlowNet and MCMC observables. This is a sanity check before committing to the full sweep, and can reveal training or convergence issues early.

**Step 6 — Run the full L=8 temperature sweep.**
Execute `run_experiment.py` and `mcmc_baseline.py` across the full temperature grid. Generate comparison plots. Interpret results in light of the earlier validation — consistency with MCMC is expected but not proof of correctness.

**Step 7 — Exploratory finite-size scaling.**
Only after Steps 1–6 are satisfactory, run `scaling.py` to check whether χ_max(L) and T*(L) scale consistently with known 2D Ising exponents. Given the small number of lattice sizes (4) and coarse temperature grid, treat any extracted exponents as preliminary estimates, not precise measurements.

---

## Section READMEs

Each script has a dedicated README explaining the physics theory and practical implementation:

| README | Covers |
|---|---|
| `README_core.md` | Ising Hamiltonian, Boltzmann distribution, GFlowNet state space, Trajectory Balance loss, network architecture, training procedure |
| `README_experiment.md` | Temperature grid design, observable estimation, convergence considerations, output format |
| `README_mcmc.md` | Metropolis-Hastings algorithm, detailed balance, thermalisation, critical slowing down, thinning |
| `README_plots.md` | Physical interpretation of each plot, dark theme setup, function-by-function description |
| `README_scaling.md` | Finite-size scaling theory, FSS exponents (γ/ν = 7/4), T*(L) extrapolation, caching behaviour |

---

## Physics Background (Brief)

The 2D Ising Hamiltonian (J=1, k=1, periodic BC):

```
H = −Σ_{⟨i,j⟩} σ_i σ_j        σ ∈ {+1, −1}
```

Boltzmann distribution:  P(x) ∝ exp(−H(x)/T)

Onsager critical temperature (infinite lattice):  Tc = 2 / ln(1 + √2) ≈ 2.269

Key observables:

| Symbol | Formula | Expected behaviour near Tc |
|---|---|---|
| \|M\| | \|Σσᵢ\| / N | Drops sharply |
| χ | N·Var(\|M\|)/T | Peaks (diverges in thermodynamic limit) |
| Cᵥ | Var(E)/(T²N) | Peaks |

---

## GFlowNet Overview

- **State**: partial spin configuration (one spin assigned per step, fixed order)
- **Action**: assign +1 or −1 to the next site
- **Reward**: R(x) = exp(−H(x)/T)  (Boltzmann weight)
- **Loss**: Trajectory Balance — `(log_Z + Σ log P_F − log R)²`
- **Network**: 4-channel CNN encoder + MLP policy head + learnable log_Z scalar

---

## Preliminary Validation Checklist

The following checks would provide initial evidence (not proof) that the GFlowNet is sampling reasonably:

1. `|M| ≈ 1` for T = 1.0 and `|M| ≈ 0` for T = 4.0
2. Susceptibility χ peaks somewhere near T ≈ 2.27
3. Observable curves are qualitatively consistent with MCMC baseline
4. Config snapshots below Tc show large aligned domains; above Tc look random
5. (Exploratory) FSS slope on log-log χ_max vs L plot is in the vicinity of 1.75

Passing these checks is necessary but not sufficient — distributional correctness requires further validation (e.g., exact enumeration at smaller L, or KL divergence estimates).

---

## Dependencies

- Python 3.10+
- PyTorch (any recent version with CUDA optional)
- NumPy
- Matplotlib
- tqdm
