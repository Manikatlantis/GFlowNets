# Section 2 — Temperature Sweep Experiment

**File:** `run_experiment.py`

---

## Theory

### 2.1  Why Sweep Temperature?

The phase transition of the 2D Ising model manifests as a singularity in thermodynamic observables at Tc ≈ 2.269 (in the thermodynamic limit). To look for signatures of this transition:

- Train a **separate GFlowNet** at each temperature T (a GFlowNet is specific to one reward, which depends on T).
- After training, sample from the learned distribution and estimate observables.
- The sweep reveals how the learned distribution changes as T crosses the critical region.

### 2.2  Temperature Grid Design

A uniform grid would waste compute on regions where observables vary slowly. A better strategy:

```
T ∈ [0.5, 1.8)     coarse step Δ = 0.2    (deep ordered phase)
T ∈ [1.8, 2.85]    fine step   Δ = 0.05   (critical region near Tc)
T ∈ (2.85, 4.5]    coarse step Δ = 0.2    (deep disordered phase)
```

This concentrates compute where the physics is most interesting.

### 2.3  Expected Behaviour at Each Regime (If Training Succeeds)

| Regime | T | Expected |M| | Expected χ |
|---|---|---|---|
| Deep ordered | 1.0 | ≈ 1.0 | small |
| Near Tc | 2.27 | ≈ 0.5 | large (peak) |
| Deep disordered | 4.0 | ≈ 0 | small |

The susceptibility peak location identifies the pseudo-critical temperature for a finite system. Whether the GFlowNet reproduces these values accurately is an empirical question that depends on training quality.

### 2.4  TB Loss and Distributional Accuracy

The TB loss L_TB measures how well the trajectory balance condition is satisfied on the trajectories sampled during training. It is a useful diagnostic but has important limitations as a proxy for distributional accuracy:

- **Low loss does not establish correct sampling.** The loss is evaluated only on trajectories the model itself generates. If the model fails to explore certain regions of configuration space, errors in those regions are invisible to the loss. A model could achieve low loss while systematically missing important modes of the Boltzmann distribution.
- **High loss does not necessarily mean poor sampling.** A model with high average loss on its sampled trajectories might still produce a reasonable marginal distribution over terminal states if the errors are balanced. (This scenario is unlikely but illustrates that loss and distributional accuracy are related but distinct.)
- **The loss landscape may have local minima** where the model assigns internally consistent probabilities to visited configurations but has collapsed onto a subset of the target distribution.
- **The simplified TB setup (Section 1.4) absorbs the backward policy** into the learnable log_Z, which means the loss reduces to a per-trajectory comparison between log_Z + Σ log P_F and log R. This is correct under our fixed-order construction but would not generalise without modification to a variable-order or branching DAG.

In practice, monitor the final loss per temperature alongside other diagnostics. The learned log_Z is expected to grow monotonically with T (higher T → broader distribution → larger Z), but monotonicity alone does not validate the distribution. Independent checks — particularly comparison against exact enumeration at small lattice sizes — are needed to assess accuracy.

### 2.5  Observable Estimation

From N sampled configurations {x₁, …, xₙ}:

```
⟨|M|⟩ = (1/N) Σᵢ |M(xᵢ)|
χ      = N · Var({|M(xᵢ)|}) / T        (fluctuation-dissipation)
Cᵥ     = Var({E(xᵢ)}) / (T² · N)      (energy fluctuations)
⟨E/N⟩ = (1/N) Σᵢ E(xᵢ) / N²
```

These estimators would be unbiased if the samples were drawn exactly from the Boltzmann distribution. Since GFlowNet samples are approximate, the estimates inherit any systematic bias in the learned distribution. The magnitude of this bias is unknown without an independent reference.

---

## Practical — What `run_experiment.py` Does

### Run order

```
python run_experiment.py
```

Takes ~10-30 min on CPU for L=8 (depends on temperature grid size and n_steps).

### Step-by-step

| Step | Code action |
|---|---|
| Build temperature grid | `np.concatenate([T_low, T_fine, T_high])` then `np.unique(np.round(..., 3))` |
| Outer loop over T | `for T in tqdm(temperatures, ...)` |
| Train GFlowNet at T | `train_gflownet(L, T, n_steps=300, batch_size=16, ...)` |
| Evaluate distribution | `evaluate_gflownet(model, L, T, n_samples=200)` |
| Accumulate results | append to `results` dict: T, mean_mag, mean_energy, chi, cv, log_Z, final_loss |
| Save | `np.savez("results/gflownet_sweep.npz", ...)` |
| Sanity check | print temperature of χ peak vs Tc |

### Key hyperparameters

| Parameter | Value | Notes |
|---|---|---|
| L | 8 | 64 spins; fast to train |
| n_steps | 300 | Training steps per T |
| batch_size | 16 | Trajectories per step |
| hidden_dim | 128 | Network width |
| lr | 1e-3 | Adam learning rate |
| n_eval | 200 | Samples for evaluation |

These hyperparameters have not been systematically tuned. Results may improve with longer training, larger batches, or learning rate schedules.

### Output file: `results/gflownet_sweep.npz`

Arrays stored:

| Key | Shape | Content |
|---|---|---|
| T | (n_temps,) | Temperature values |
| mean_mag | (n_temps,) | Mean \|M\| per site |
| mean_energy | (n_temps,) | Mean E/N |
| chi | (n_temps,) | Susceptibility |
| cv | (n_temps,) | Specific heat |
| log_Z | (n_temps,) | Learned log partition function |
| final_loss | (n_temps,) | TB loss at last training step |

Load with:
```python
d = np.load("results/gflownet_sweep.npz")
T, chi = d["T"], d["chi"]
```
