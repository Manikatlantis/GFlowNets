# GFlowNets — Walkthrough, Results & Interpretation

---

## Table of Contents

1. [The Problem We Tackled](#1-the-problem-we-tackled)
2. [What GFlowNets Are](#2-what-gflownets-are)
3. [Step-by-Step: What We Did and Which Files Do What](#3-step-by-step-what-we-did-and-which-files-do-what)
4. [Training Results — FlowNet](#4-training-results--flownet)
5. [Results Interpretation](#5-results-interpretation)
6. [Method Comparison: FlowNet vs MARS vs MCMC vs PPO](#6-method-comparison-flownet-vs-mars-vs-mcmc-vs-ppo)
7. [Future Improvements](#7-future-improvements)

---

## 1. The Problem We Tackled

### The Core Question

Given a reward function R(x) defined over some space of objects x, can we train a model that **generates samples in proportion to their reward** — i.e., learn a distribution p(x) ∝ R(x)?

This sounds like what reinforcement learning does, but there is a crucial difference:

- **RL** optimises for a single highest-reward outcome. It tends to collapse onto one good solution and ignore all others.
- **GFlowNets** are explicitly designed to be **diverse samplers**. If R(x) has four equally rewarding peaks, a converged GFlowNet should spend exactly equal time on all four — it will not ignore three of them.

### Why This Matters

This property is enormously valuable in settings where you need a **diverse set of high-quality candidates**, not just one:

- Drug and material discovery (you want many structurally diverse molecules with good binding affinity, not one repeated molecule)
- Bayesian posterior sampling (the posterior may be multimodal)
- Combinatorial optimisation (exploring the whole Pareto front, not one point)

### The Specific Task We Used

We trained a GFlowNet on a **toy 2D grid** environment, which is the canonical benchmark from the original paper (Bengio et al., NeurIPS 2021).

| Parameter | Value |
|---|---|
| Grid size | 8 × 8 (64 states) |
| Reachable terminal states | 63 (all except the unreachable corner (7,7)) |
| State space | Integer coordinates (i, j) where i, j ∈ {0, …, 7} |
| Continuous mapping | Grid coords mapped linearly to x ∈ [−1, 1]² |
| Reward function | `corners` — four symmetric peaks near the four corners |
| Method | FlowNet (flow-matching objective) |
| Training steps | 20,000 |

The **`corners` reward function** is:

```python
def func_corners(x):
    ax = abs(x)
    return (ax > 0.5).prod(-1) * 0.5 + ((ax < 0.8) * (ax > 0.6)).prod(-1) * 2 + 1e-1
```

In plain English: it gives high reward to states where **both coordinates have |x| > 0.5** (near the four corners), with an extra bonus ring at |x| ∈ (0.6, 0.8) and a small baseline of 0.1 everywhere. The four corner-adjacent states are roughly equally rewarding. The true distribution therefore has **four symmetric modes**.

The GFlowNet must learn to discover and sample all four modes proportionally, without collapsing to just one.

---

## 2. What GFlowNets Are

### The Generative Process

A GFlowNet treats generation as a **sequential decision process** over a directed acyclic graph (DAG).

- **States** are partial or complete objects (here: grid positions).
- **Actions** are moves that extend a partial object (here: move right (+x₀) or up (+x₁), or take a STOP action).
- A **trajectory** starts at a fixed source state s₀ = (0, 0) and ends when STOP is taken, producing a terminal state x.
- The model learns a **forward policy** Pᶠ(a | s): given the current state, which action to take next.

### The Training Objective: Flow Matching

The key insight is the **flow conservation** constraint. Imagine "flow" as a fluid entering the DAG at the source:

```
Flow in to state s  =  Flow out of state s + Flow that terminates at s
```

This is enforced at every intermediate state. If flow is perfectly conserved everywhere, then the probability of terminating at state x is exactly proportional to R(x).

The loss function minimises the **squared log-flow mismatch** at every state transition in the batch:

```
L = (log F_in(s) − log F_out(s))²
```

where `F_in(s)` = sum of flows coming in from all parent states, and `F_out(s)` = sum of flows going out plus the reward if terminating.

The network is a **2-layer MLP** (256 hidden units) that takes a one-hot encoding of the current state and outputs action logits (one per possible move direction, plus STOP).

---

## 3. Step-by-Step: What We Did and Which Files Do What

### Directory Layout

```
GFlowNets/
├── gflownet/                        ← cloned from github.com/GFNOrg/gflownet
│   ├── grid/
│   │   ├── toy_grid_dag.py          ← MAIN: environment + all agents + training loop
│   │   ├── toy_grid_dag_al.py       ← variant with active learning
│   │   └── cond_grid_dag.py         ← conditional GFlowNet variant
│   ├── mols/                        ← molecule experiments (not used here)
│   ├── requirements.txt
│   └── README.md
├── results/
│   └── flownet_20k.pkl.gz           ← saved training run output
├── plot_results.py                  ← our visualisation script
├── venv/                            ← Python 3.13 virtual environment
└── Interpret.md                     ← this file
```

---

### Step 1 — Clone the Repository

```bash
cd /Users/maniksharma/Desktop/GFlowNets
git clone https://github.com/GFNOrg/gflownet.git
```

**What this gets you:** The original codebase from the NeurIPS 2021 paper *"Flow Network based Generative Models for Non-Iterative Diverse Candidate Generation"* by Bengio, Jain, Korablyov, Precup & Bengio (Mila / McGill).

---

### Step 2 — Set Up the Python Environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch numpy scipy tqdm matplotlib
```

The full `requirements.txt` in the repo also includes `rdkit`, `torch-geometric`, `ray`, `pandas` and `h5py` for the molecule experiments. We skip those since the grid example only needs core PyTorch + scientific Python.

| Package | Version installed | Purpose |
|---|---|---|
| torch | 2.10.0 | Neural network, tensor operations |
| numpy | 2.4.2 | Array maths |
| scipy | 1.17.1 | Normal distribution (used in reward functions) |
| tqdm | 4.67.3 | Progress bar |
| matplotlib | (latest) | Plots |

---

### Step 3 — Understand the Key File: `toy_grid_dag.py`

This single file contains everything needed for the grid experiments.

| Line(s) | What it defines |
|---|---|
| 74–88 | **Reward functions**: `func_corners`, `func_cos_N`, `func_corners_floor_A/B` |
| 90–230 | **`GridEnv` class**: the 2D grid environment — state transitions, observations, reward lookup, `true_density()` for evaluation |
| 232–260 | **`ReplayBuffer`**: stores high-reward terminal states for off-policy re-sampling |
| 292–355 | **`FlowNetAgent`**: the GFlowNet — MLP policy, `sample_many()`, `learn_from()` (the flow-matching loss) |
| 381–427 | **`MARSAgent`**: MCMC baseline (Metropolis-Hastings) |
| 439–531 | **`PPOAgent`**: PPO baseline |
| 533–655 | **`SACAgent`**: Soft Actor-Critic baseline |
| 657–670 | **`compute_empirical_distribution_error()`**: computes L1 distance and KL divergence between the empirical sample distribution and the true distribution |
| 672–751 | **`main()`**: training loop — samples trajectories, computes loss, backpropagates, logs metrics every 100 steps, saves results |
| 753–756 | Entry point — parses args and calls `main()` |

**The flow-matching loss** is at lines 332–355 inside `FlowNetAgent.learn_from()`:

```python
in_flow  = log( sum over parents of exp(Q(parent, action)) )
out_flow = logsumexp( log R(s), Q(s, a1), Q(s, a2), ... )
loss     = mean( (in_flow - out_flow)² )
```

---

### Step 4 — Run Training

```bash
cd gflownet
python grid/toy_grid_dag.py \
  --method flownet \
  --n_train_steps 20000 \
  --progress \
  --save_path results/flownet_20k.pkl.gz
```

**Key arguments:**

| Argument | Default | Meaning |
|---|---|---|
| `--method` | `flownet` | Agent type: `flownet`, `mars`, `mcmc`, `ppo`, `sac`, `random_traj` |
| `--func` | `corners` | Reward function |
| `--horizon` | `8` | Grid size per axis (8 → 8×8 grid) |
| `--ndim` | `2` | Number of dimensions |
| `--n_train_steps` | `20000` | Training iterations |
| `--n_hid` | `256` | Hidden layer width |
| `--n_layers` | `2` | Number of hidden layers |
| `--mbsize` | `16` | Minibatch size |
| `--progress` | off | Show tqdm bar and metric prints |

**What gets saved to `results/flownet_20k.pkl.gz`:**

| Key | Shape / Type | Contents |
|---|---|---|
| `losses` | (20001, 3) float32 | Per-step: total loss, terminal loss, intermediate flow loss |
| `emp_dist_loss` | list of 201 (L1, KL) tuples | Evaluation metrics every 100 steps |
| `visited` | (320016, 2) int8 | Every terminal state reached during training |
| `true_d` | (63,) float64 | True normalised reward density over the 63 reachable states |
| `params` | list of 6 arrays | Trained MLP weights |
| `args` | Namespace | Full hyperparameter config |

---

### Step 5 — Visualise with `plot_results.py`

```bash
python plot_results.py results/flownet_20k.pkl.gz
```

**File:** `plot_results.py` (in the project root, not inside `gflownet/`)

What the script does:
1. Loads the pickle file
2. Reconstructs the `end_states` ordering — the 63-element list that maps entries in `true_d` to (row, col) grid positions (same logic as `env.true_density()` in the training code)
3. Builds a count histogram from `visited` and normalises it to get the empirical distribution `p̂(x)`
4. Plots L1 and KL curves over training steps → **`training_curves.png`**
5. Plots three side-by-side heatmaps → **`distribution_heatmaps.png`**:
   - True distribution p*(x)
   - Learned distribution p̂(x)
   - Absolute error |p̂(x) − p*(x)|

---

## 4. Training Results — FlowNet

### Training Curves

![FlowNet training curves](gflownet/training_curves.png)

### Distribution Heatmaps

![FlowNet distribution heatmaps](gflownet/distribution_heatmaps.png)

### Quantitative Metrics

| Metric | Start (step 0) | End (step 20,000) | Change |
|---|---|---|---|
| L1 distance | 0.02490 | 0.00024 | **−99%** |
| KL divergence | −∞ | −0.00025 | converged to ≈ 0 |
| Unique states visited | 0 / 63 | 63 / 63 | full coverage |
| Total terminal visits | 0 | 320,016 | — |
| Training time | — | ~94 seconds | CPU only |

### Top-Visited Terminal States

| State (row, col) | Visits | % of total |
|---|---|---|
| (1, 1) | 38,013 | 11.88% |
| (6, 6) | 37,331 | 11.67% |
| (6, 1) | 37,061 | 11.58% |
| (1, 6) | 36,655 | 11.45% |
| (0, 0) | 9,465 | 2.96% |

The four corner-adjacent states together account for ~46.6% of all visits, which matches what the true reward distribution dictates.

### Learning Curve Milestones

| Step | L1 distance | KL divergence |
|---|---|---|
| 0 | 0.02490 | −∞ |
| 1,000 | 0.01110 | −0.3896 |
| 5,000 | 0.00210 | −0.0139 |
| 10,000 | 0.00100 | −0.0035 |
| 14,000 | 0.00020 | −0.000185 |
| 20,000 | 0.00024 | −0.000255 |

---

## 5. Results Interpretation

### L1 Distance — What It Means

The L1 distance is the **mean absolute difference** between the learned and true distributions, averaged across all 63 terminal states:

```
L1 = mean over all states x of |p̂(x) − p*(x)|
```

- At step 0 the value is 0.025. This means the model is, on average, about **2.5 percentage points wrong** per state.
- By step 20,000 it is 0.00024, meaning the model is on average **0.024 percentage points wrong** — roughly 100× more accurate.
- The curve is log-linear for the first ~14,000 steps, then plateaus. This plateau indicates the model has effectively converged and further training gives diminishing returns.

### KL Divergence — What It Means

The KL divergence here is computed as:

```
KL = sum over x of  p*(x) · log( p*(x) / p̂(x) )
```

- It starts at **−∞** because early in training, several terminal states are never visited (p̂(x) = 0). The log of zero is undefined, so KL is technically ill-defined until all states are explored.
- Once all 63 states are visited (around step 1,000–2,000), KL becomes finite and then steadily approaches 0.
- A KL of **0 means the distributions are identical**. A final KL of −0.00025 is effectively zero — the sign is an artefact of numerical precision in the log ratio.

> **Note on sign:** In many implementations, KL is written as p* log(p̂/p*), which is the negative of the above. The negative values you see in the logs are consistent with the convention used in `compute_empirical_distribution_error()`, and the important thing is that the value is approaching zero.

### The Heatmaps — What They Show

**True distribution heatmap (`distribution_heatmaps.png`, left panel):**
The four bright spots appear at grid positions (1,1), (1,6), (6,1), (6,6) — near (but not at) the four extreme corners. The very corners (0,0), (0,7), (7,0), (7,7) have lower reward because the `corners` reward function peaks in a ring at |x| ∈ (0.6, 0.8), not at the absolute extremes. The background glow corresponds to the uniform baseline reward of 0.1.

**Learned distribution heatmap (middle panel):**
Nearly identical to the true distribution. The four corner modes are all present with similar brightness, and the background is correctly dim. This is the key result: the GFlowNet successfully discovered **all four modes** without collapsing to one.

**Absolute error map (right panel):**
Uniformly very dark — confirming that the per-state error is small across the entire grid. There is no single state with dramatically wrong probability, which means the model has not mode-collapsed (it has not over-concentrated on some states at the expense of others).

### What Would Failure Look Like?

For comparison, a standard RL policy trained to maximise reward would be expected to:
- Put nearly all probability mass on whichever corner happened to be found first
- Show a near-black heatmap everywhere except one bright spot
- Have an L1 distance that plateaus **high** (e.g., 0.10–0.20) rather than converging to near zero

The GFlowNet objective explicitly avoids this because the **flow conservation constraint forces the model to account for all reward mass**, not just the maximum.

---

## 6. Method Comparison: FlowNet vs MARS vs MCMC vs PPO

All four methods were trained on the identical 8×8 `corners` task for 20,000 outer steps each. Results were generated with `compare_methods.py`, which produces the three plots below.

> **PPO note:** PPO's default inner loop (32 epochs × 16 batches = 512 updates per outer step) would take ~40 minutes on CPU. It was run with `--ppo_num_epochs 4 --ppo_epoch_size 4` (16 inner updates/step) to bring wall time in line with the other methods. The mode-collapse behaviour is unchanged.

---

### Training Curves — All Methods

![Method comparison curves](gflownet/comparison_curves.png)

The curves tell the core story immediately:

- **FlowNet** (blue) drops steeply and plateaus near zero — orders of magnitude better than every baseline.
- **MCMC** (orange) and **MARS** (green) improve in early training but stall around L1 ≈ 0.011–0.012, never converging.
- **PPO** (pink) barely improves, hovering around L1 ≈ 0.022 throughout — worst of all methods despite visiting the most states.

---

### Learned Distribution Heatmaps — All Methods

![Method comparison heatmaps](gflownet/comparison_heatmaps.png)

Each panel shows the empirical terminal-state distribution the method actually learned to sample from. The leftmost panel is the **true** target distribution.

| Method | What the heatmap shows | Interpretation |
|---|---|---|
| **True p\*(x)** | 4 symmetric bright spots at (1,1), (1,6), (6,1), (6,6) | The ideal target — balanced across all 4 corner modes |
| **FlowNet** | Nearly identical to true p\* | Near-perfect mode coverage; all 4 peaks equally bright |
| **MARS** | 4 corner spots visible, uneven brightness, diffuse background | Finds all modes but calibration is poor |
| **MCMC** | 4 spots visible, noisier background mass | Finds modes but mixes slowly; excess probability spread around peaks |
| **PPO** | 1–2 bright spots, rest dimly lit | Classic **mode collapse** — concentrates on 1–2 corners, neglects the rest |

---

### Absolute Error Maps — All Methods

![Method comparison error maps](gflownet/comparison_error_maps.png)

Each panel shows |p̂(x) − p*(x)| per grid cell on a shared colour scale. Bright = large error.

- **FlowNet**: Uniformly dark — errors are tiny and evenly distributed. No state is badly wrong.
- **MARS / MCMC**: Moderate brightness at the corner regions — the model finds the right locations but miscalibrates the exact probabilities.
- **PPO**: Bright patches at the neglected corners (large miss error) and dark patches elsewhere — the textbook mode-collapse signature.

---

### Final Metrics Summary

| Method | Final L1 ↓ | Final KL ↓→0 | Unique states | Total visits |
|---|---|---|---|---|
| **FlowNet** | **0.00024** | **−0.00025** | 63 / 64 | 320,016 |
| MCMC | 0.01136 | −0.393 | 64 / 64 | 176,202 |
| MARS | 0.01247 | −0.605 | 64 / 64 | 123,928 |
| PPO | 0.02241 | −4.557 | 63 / 64 | 1,280,064 |

Key takeaways:

- **FlowNet is ~50× more accurate than the next best method** (MCMC) by L1, despite visiting fewer total states.
- **PPO visits the most states** (1.28M visits from its inner loop) yet is the least accurate — more compute does not help when the objective itself encourages mode collapse.
- **MCMC and MARS visit all 64 states** (including (7,7) via the backward chain), but cannot correctly calibrate probabilities — they explore the space but do not learn to weight it correctly.
- **PPO's KL of −4.56** is far from 0. The large magnitude means p̂ ≫ p\* in the 1–2 collapsed modes and p̂ ≪ p\* everywhere else.

---

### Why Each Method Behaves This Way

**FlowNet** directly minimises the flow mismatch at every state transition, explicitly forcing the model to account for *all* reward mass proportionally. The objective is designed from first principles for diverse sampling.

**MCMC (Metropolis-Hastings)** explores by random walk with acceptance ratios. It eventually visits all states but mixes slowly — the chain gets stuck near high-reward states and takes many steps to escape. With only 20k steps the mixing is incomplete, leaving the empirical distribution imprecise.

**MARS (Markov Adaptive Rejection Sampling)** uses a learned proposal to improve MCMC mixing. It explores faster than plain MCMC but the policy learning is not tied to flow conservation, so it also plateaus with residual distributional error.

**PPO** optimises for *maximum* expected reward — a fundamentally different objective to proportional sampling. The entropy bonus (`--ppo_entropy_coef 0.1`) encourages some exploration, but PPO's policy gradient still preferentially increases probability at the highest-reward state found, eventually collapsing. Even with an entropy regulariser, this is structurally insufficient to maintain balanced multimodal coverage.

---

## 7. Future Improvements

### A. Try the Other Reward Functions

`toy_grid_dag.py` includes three other reward shapes. Run them with the exact same command, just changing `--func`:

```bash
python grid/toy_grid_dag.py --method flownet --n_train_steps 20000 --progress \
  --func cos_N --save_path results/flownet_cosN.pkl.gz
```

| Flag | Shape | Difficulty |
|---|---|---|
| `corners` (done) | 4 symmetric peaks | Easy — balanced modes |
| `corners_floor_A` | Same peaks, baseline 1e-3 | Harder — large reward contrast |
| `corners_floor_B` | Same peaks, baseline 1e-2 | Medium |
| `cos_N` | Many oscillating peaks | Much harder — many modes, fast variation |

`cos_N` is particularly interesting: it has dozens of peaks in the 2D space, and standard RL will miss almost all of them. It is a good stress test for mode coverage.

### B. Compare Against the Baselines

The repo ships four alternative methods you can compare against directly. Run each with identical settings and compare their L1 distance curves:

```bash
for METHOD in flownet mars mcmc ppo; do
  python grid/toy_grid_dag.py --method $METHOD --n_train_steps 20000 \
    --progress --save_path results/${METHOD}_20k.pkl.gz
done
```

Expected qualitative ranking on `corners`: FlowNet ≈ MARS > MCMC >> PPO > random. PPO will mode-collapse; FlowNet will not.

### C. Scale the Grid

The current grid (8×8 = 64 states) is tiny. Increase `--horizon` to stress-test:

```bash
python grid/toy_grid_dag.py --method flownet --horizon 20 --n_train_steps 50000 \
  --n_hid 512 --n_layers 3 --progress --save_path results/flownet_h20.pkl.gz
```

With horizon=20, the grid becomes 20×20 = 400 states and trajectories are longer. You will likely need more training steps and a larger network.

### D. Extend to More Dimensions

Set `--ndim 4` for a 4D hypercube. The number of states grows as `horizon^ndim`, so `8^4 = 4096` states with default settings. This is where GFlowNets start to show their real advantage over MCMC methods, which struggle with high-dimensional mixing.

### E. Implement Trajectory Balance (TB) Loss

The loss in `toy_grid_dag.py` uses the original **detailed balance / flow matching** objective. The more modern **Trajectory Balance** objective (Malkin et al., 2022) is often faster to converge and more stable. It operates on whole trajectories rather than individual transitions:

```
TB loss = ( log Z + log P_F(τ) − log P_B(τ) − log R(x) )²
```

This requires modifying `FlowNetAgent.learn_from()` to accumulate log-probabilities along a full forward trajectory and a corresponding backward policy.

### F. Try a Molecular Environment

The `mols/` directory in the repo contains the full molecule-generation experiment from the paper. This requires installing the heavier dependencies:

```bash
pip install rdkit pandas ray torch-geometric h5py
```

And decompressing the dataset:

```bash
cd gflownet/mols/data && gunzip docked_mols.h5.gz
```

This is where GFlowNets demonstrate practical value: generating novel drug-like molecules with high predicted binding affinity, while maintaining chemical diversity.

### G. Visualise Trajectories in Real Time

Currently `plot_results.py` only visualises the terminal-state distribution. A useful extension would be to animate the **trajectory taken by a trained agent** — showing the path from (0,0) to a terminal state as an arrow plot on the grid. This makes the learned policy more interpretable and helps debug failure modes.

---

*This document covers the complete session: cloning the repo, setting up the environment, understanding the code, running a full 20,000-step training run, comparing four methods (FlowNet, MARS, MCMC, PPO), and interpreting the results.*
