# Section 1 — Core: Ising Model + GFlowNet Policy

**File:** `ising_gflownet.py`

---

## Theory

### 1.1  The 2D Ising Model

The 2D Ising model places binary spins σ ∈ {+1, −1} on an L×L square lattice with periodic boundary conditions. The energy (Hamiltonian) is:

```
H = −J Σ_{⟨i,j⟩} σ_i σ_j
```

where ⟨i,j⟩ denotes nearest-neighbour pairs and J = 1 (ferromagnetic). At temperature T, configurations are distributed according to the Boltzmann distribution:

```
P(x) = (1/Z) exp(−H(x) / kT)     k = 1
```

The partition function Z = Σ_x exp(−H(x)/T) is generally intractable to compute for non-trivial lattice sizes (2^{L²} states).

**Onsager's exact result** for the critical temperature on the infinite square lattice:

```
Tc = 2J / (k ln(1 + √2)) ≈ 2.269
```

Below Tc: spins tend to align → large |M|, ferromagnetic order.
Above Tc: thermal disorder dominates → |M| → 0, paramagnetic phase.
At Tc: second-order phase transition, diverging susceptibility and correlation length (in the thermodynamic limit).

---

### 1.2  Key Thermodynamic Observables

| Observable | Formula | Physical meaning |
|---|---|---|
| Magnetisation | \|M\| = \|Σσᵢ\| / N | Order parameter; expected to drop near Tc |
| Energy per site | E/N | Mean energy density |
| Susceptibility | χ = N·Var(\|M\|) / T | Expected to peak near Tc |
| Specific heat | Cᵥ = Var(E) / (T²·N) | Also expected to peak near Tc |

These are estimated from samples — no exact partition function needed. The accuracy of these estimates depends on both sample quality and sample size.

---

### 1.3  GFlowNets — Sequential Construction of Spin Configs

A GFlowNet (Bengio et al., 2021) learns a **forward policy** P_F that builds objects step by step. The theoretical result is that if the TB objective reaches its global minimum of zero over *all* possible trajectories (not just sampled ones), and the network has sufficient capacity to represent the required policy, then the marginal probability of generating configuration x equals R(x)/Z. In practice, these conditions are never exactly met — finite network capacity, finite training, and incomplete state-space coverage mean the learned distribution is an approximation whose quality must be verified empirically.

**State space (simplified fixed-order construction):**

This implementation uses a simplified construction DAG: spins are assigned in a **fixed sequential order** (site 0, then site 1, …, then site N−1). This means there is exactly one trajectory leading to each terminal configuration. The general GFlowNet framework allows arbitrary DAG structures with multiple paths to the same terminal state, but the fixed-order setup simplifies both the backward policy and the loss computation (see Section 1.4).

- Initial state s₀: empty L×L lattice (all sites unassigned, value 0)
- At each step t: assign spin +1 or −1 to site t (the ordering is fixed, not learned)
- Terminal state sₙ: fully assigned lattice — all N = L² sites filled

**Reward:** For a terminal configuration x:

```
R(x) = exp(−E(x)/T)       (unnormalized Boltzmann weight)
```

The goal is to learn a policy whose sampling distribution approximates the Boltzmann distribution P(x) ∝ R(x). The degree to which this holds in practice is an empirical question.

---

### 1.4  Trajectory Balance (TB) Loss

For a complete trajectory τ = (s₀ → s₁ → … → sₙ), the TB objective enforces:

```
Z · P_F(τ) = R(x) · P_B(τ)
```

Taking logs and squaring gives the TB loss:

```
L_TB = ( log Z + Σₜ log P_F(aₜ | sₜ) − log R(x) − Σₜ log P_B(sₜ | sₜ₊₁) )²
```

**Backward policy P_B under fixed-order construction:**

Because spins are assigned in a fixed order (site 0, 1, …, N−1), each terminal configuration is produced by exactly one forward trajectory. The backward path is therefore deterministic: given a complete configuration, the only valid reverse is to remove site N−1, then N−2, and so on. At each backward step there is exactly one parent state, so P_B(sₜ | sₜ₊₁) = 1 for every step, and the backward contribution vanishes:

```
Σₜ log P_B(sₜ | sₜ₊₁) = 0
```

This reduces the TB loss to:

```
L_TB = ( log_Z + Σₜ log P_F(aₜ | sₜ) − log R(x) )²
```

The backward term drops out entirely — not because of an approximation, but because the fixed construction order makes the backward path deterministic. This is a structural property of our simplified DAG (one trajectory per terminal state) and does not hold for general GFlowNet DAGs where multiple forward trajectories can reach the same terminal state.

**log_Z is a learnable scalar parameter** trained jointly with the network. If the model converges well, log_Z should approximate log Z of the true partition function, though the quality of this estimate is only as good as the overall policy convergence.

**What low TB loss does and does not tell us:**

The TB loss is evaluated only on trajectories that the model itself generates during training. A small loss on these trajectories means the balance condition is approximately satisfied *for the configurations the model tends to produce*. It does not guarantee:
- that the model visits all important regions of configuration space (mode coverage)
- that the balance condition holds for configurations the model rarely or never generates
- that the marginal distribution over terminal states matches the target

In short, low TB loss is encouraging but not sufficient evidence of distributional accuracy. Independent validation (e.g., comparison to exact enumeration at small L) is needed.

---

### 1.5  Network Architecture

**4-channel input encoding** per L×L grid:

| Channel | Meaning |
|---|---|
| ch0 is_up | 1 if site spin = +1 |
| ch1 is_down | 1 if site spin = −1 |
| ch2 is_empty | 1 if site unassigned |
| ch3 cursor | 1 only at the current site being filled |

The cursor channel tells the network which site to assign at this step — critical for a fixed sequential ordering where the "current" site cannot be inferred from emptiness alone.

**Conv encoder:**
```
Conv2d(4→32, k=3, pad=1) → ReLU
Conv2d(32→64, k=3, pad=1) → ReLU
Conv2d(64→64, k=3, pad=1) → ReLU
```

**Policy head:**
```
Flatten → Linear(64L², 128) → ReLU → Linear(128, 2) → log_softmax
```

Output: [log P(spin_up), log P(spin_down)] for the current site.

---

### 1.6  Training Procedure

Each training step:
1. **Sample phase** (no gradient): roll out B trajectories using current policy with ε-greedy exploration, record the action taken at each site.
2. **Gradient phase**: replay the same trajectories through the network *with* gradient tracking, accumulate Σₜ log P_F.
3. Compute TB loss; backprop; clip gradients (max norm 1.0); Adam step.
4. Anneal ε linearly from 0.3 → 0.05 over training.

The two-phase design is needed because discrete spin actions are not differentiable — we differentiate only through the log-probabilities (the continuous network outputs), not through the spin values themselves.

---

## Practical — Functions in `ising_gflownet.py`

| Function / Class | Role |
|---|---|
| `energy(config, L)` | Compute total Hamiltonian H for one configuration. Uses `np.roll` for periodic BC. |
| `energy_batch(configs, L)` | Vectorised energy over a batch of configs (shape B×L²). |
| `magnetization(config)` | Mean absolute magnetisation per site \|M\| = \|mean(σ)\|. |
| `boltzmann_log_reward(config, L, T)` | Returns log R(x) = −E(x)/T. Used as the target signal. |
| `IsingGFlowNet.__init__` | Builds conv encoder (4 channels) + MLP policy head + scalar `log_Z` parameter. |
| `IsingGFlowNet.forward(partial_config, current_site)` | Constructs 4-channel tensor with cursor; returns log P([up, down]). |
| `train_gflownet(L, T, ...)` | Full training loop: sample → replay → TB loss → Adam. Returns `(model, losses)`. |
| `evaluate_gflownet(model, L, T, ...)` | Sample N configs at ε=0; compute \|M\|, E/N, χ, Cᵥ, log_Z. |
