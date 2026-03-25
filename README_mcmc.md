# Section 3 — Metropolis-Hastings MCMC Baseline

**File:** `mcmc_baseline.py`

---

## Theory

### 3.1  Why MCMC?

The GFlowNet is an amortised sampler — it learns a neural policy that can generate samples in a single forward pass, but requires training and provides only approximate samples. Metropolis-Hastings MCMC is a classical sampling algorithm whose stationary distribution is the Boltzmann distribution by construction. In the limit of infinite thermalisation and infinite samples, MCMC observables converge to the true values. In practice, all MCMC runs are finite and carry their own sources of error.

We use MCMC as a **classical baseline** for two purposes:

1. **Comparison**: if GFlowNet and MCMC observables are qualitatively consistent, this is one piece of supporting evidence that the GFlowNet has learned a reasonable approximation. However, agreement between two approximate methods cannot substitute for validation against exact results (see Validation Roadmap in README.md).
2. **Efficiency context**: comparing the computational cost each method requires for comparable observable estimates.

### 3.2  Metropolis-Hastings Algorithm

Starting from any configuration x₀, at each step:

1. Propose a new configuration x' by flipping a randomly chosen single spin.
2. Compute the energy change: ΔE = E(x') − E(x).
3. Accept the proposal with probability:

```
A(x → x') = min(1, exp(−ΔE/T))
```

This acceptance rule satisfies detailed balance:

```
P(x) · A(x → x') = P(x') · A(x' → x)
```

which guarantees that the Boltzmann distribution P(x) ∝ exp(−E/T) is the unique stationary distribution of the chain (given the chain is ergodic, which single-spin-flip Metropolis on a finite lattice satisfies). Convergence to stationarity is asymptotically guaranteed but requires sufficient thermalisation time, which is problem- and temperature-dependent and can be difficult to verify in practice.

**Efficiency note:** For a single-spin Metropolis flip in the Ising model, ΔE = 2σᵢ Σ_{j∈nb(i)} σⱼ, which only requires summing 4 neighbours — O(1) per proposal.

### 3.3  One Sweep = N Proposals

A "sweep" consists of N = L² single-spin flip attempts, one per site (chosen randomly with replacement). This is the standard unit of MCMC time for lattice models.

### 3.4  Thermalisation (Burn-in)

The chain must run long enough to lose memory of the initial configuration before samples can be treated as draws from the stationary distribution. We discard the first n_warmup sweeps. The required thermalisation time grows near Tc due to **critical slowing down** — the autocorrelation time τ diverges as |T − Tc|^{−zν} where z ≈ 2 for single-spin-flip algorithms like Metropolis.

Whether n_warmup = 3000 sweeps is sufficient at all temperatures (especially near Tc for L=8) has not been rigorously verified. Verifying this would require measuring the integrated autocorrelation time, which is not currently implemented. Cluster algorithms (Wolff, Swendsen-Wang) would largely eliminate critical slowing down but are not used here.

GFlowNets generate each sample independently via the forward policy, so they do not suffer from autocorrelation. However, this independence holds for the *learned* distribution, which is itself an approximation to the target — independent samples from the wrong distribution are not useful.

### 3.5  Thinning

Consecutive MCMC samples are correlated. To reduce autocorrelation, we only record every n_thin sweeps. With n_thin = 5, successive recorded samples should have lower (but generally non-zero) correlation. Whether n_thin = 5 is sufficient depends on the actual autocorrelation time, which varies with temperature and is longest near Tc.

Important: thinning reduces correlation between recorded samples but does not eliminate it, and it does not increase the total statistical information extracted from the chain — it simply discards intermediate samples. Thinning is a practical convenience for variance estimation, not a proof of sample independence.

### 3.6  Warm Start Strategy

Below Tc the equilibrium state is nearly fully magnetised. Starting from a random configuration would require the chain to find global order from scratch, increasing thermalisation time. Instead:
- T < Tc: start from all-spins-up configuration (close to equilibrium)
- T > Tc: start random (disordered state is typical of equilibrium)

This heuristic reduces thermalisation time but does not eliminate the need for adequate burn-in, and its effectiveness depends on how close the initial state actually is to a typical equilibrium configuration at each T.

### 3.7  Observable Estimation

Identical to the GFlowNet case (Section 2.5). Since MCMC samples are correlated, the effective sample size is smaller than the nominal n_samples. Thinning partially mitigates this but does not fully correct it. Naive error bars computed from correlated samples will underestimate the true uncertainty.

### 3.8  Current Limitations of This Baseline

This MCMC implementation is a reasonable classical baseline but has limitations that should be kept in mind when interpreting results:

- **Finite warmup.** n_warmup = 3000 sweeps is a conventional choice for small lattices but has not been validated for this specific setup. Near Tc, critical slowing down may require significantly more sweeps for the chain to reach stationarity. Without autocorrelation measurements, we cannot confirm that burn-in is complete.
- **Finite sample count.** n_samples = 500 configurations provide limited statistical precision, particularly for variance-based estimators (χ, Cᵥ) which require many samples to converge. No error bars are currently computed.
- **Residual autocorrelation.** Thinning by n_thin = 5 sweeps reduces but does not eliminate correlations between recorded samples. The actual integrated autocorrelation time τ_int has not been measured. Near Tc, τ_int can be much larger than 5 sweeps for single-spin-flip dynamics, meaning recorded samples may still be substantially correlated.
- **No independence guarantee.** Thinning is a heuristic, not a proof of independence. To rigorously establish that samples are approximately independent would require estimating τ_int and setting n_thin ≫ τ_int.
- **Not a substitute for exact validation.** Even well-converged MCMC gives statistical estimates with finite-sample noise. For the small lattice sizes used in this project (L ≤ 12), exact enumeration at L = 3 or 4 would provide an unambiguous reference that MCMC cannot match. The Validation Roadmap (README.md) calls for verifying MCMC against exact results before relying on it as a baseline at larger L.

---

## Practical — What `mcmc_baseline.py` Does

### Run order

```
python mcmc_baseline.py
```

Faster than the GFlowNet sweep (no training required); runs in ~5-15 min on CPU.

### Key functions

| Function | Role |
|---|---|
| `init_config(L, mode)` | Initialise spin lattice. `mode="up"` for all-spins-up (used below Tc), `mode="random"` otherwise. |
| `energy(config, L)` | Compute total energy H using `np.roll` for periodic BC. Same formula as in `ising_gflownet.py`. |
| `magnetization(config)` | Mean absolute magnetisation per site. |
| `metropolis_sweep(config, L, beta)` | One full sweep: N random single-spin flip attempts with Metropolis acceptance. Modifies `config` in-place. |
| `run_mcmc(L, T, n_warmup, n_samples, n_thin)` | Full MCMC run at one temperature: thermalise, then collect samples with thinning. Returns dict of observables. |

### Step-by-step

| Step | Code action |
|---|---|
| Build temperature grid | Same grid as `run_experiment.py` |
| Outer loop over T | `for T in tqdm(temperatures, ...)` |
| Run MCMC | `run_mcmc(L, T, n_warmup=3000, n_samples=500, n_thin=5)` |
| Accumulate results | append to `results` dict |
| Save | `np.savez("results/mcmc_sweep.npz", ...)` |

### MCMC hyperparameters

| Parameter | Value | Notes |
|---|---|---|
| n_warmup | 3000 | Sweeps discarded for thermalisation |
| n_samples | 500 | Configurations collected |
| n_thin | 5 | Sweeps between recorded samples |
| Warm start | yes | All-up below Tc, random above |

These parameters follow standard practice for small lattices but have not been validated via autocorrelation analysis for this specific setup.

### Output file: `results/mcmc_sweep.npz`

| Key | Shape | Content |
|---|---|---|
| T | (n_temps,) | Temperature values |
| mean_mag | (n_temps,) | Mean \|M\| per site |
| mean_energy | (n_temps,) | Mean E/N |
| chi | (n_temps,) | Susceptibility |
| cv | (n_temps,) | Specific heat |

### What to look for in the comparison

If both methods are working reasonably:
- `gfn["mean_mag"]` and `mcmc["mean_mag"]` should show similar trends across T
- Both χ curves should peak in the vicinity of T ≈ 2.27
- Both Cᵥ curves should peak near Tc
- Energy curves should be qualitatively similar (continuous, with inflection near Tc)

Significant discrepancies could indicate GFlowNet undertraining, insufficient MCMC thermalisation, or both. Quantitative agreement should not be assumed without further analysis (e.g., error bars, multiple independent runs, or comparison to exact small-system results).
