# GFlowNets for Boltzmann Sampling in the 2D Ising Model — Progress Report

**PHYS 487 — UMass Boston**

---

**Abstract.**
This report summarizes progress on applying Generative Flow Networks (GFlowNets) to sample spin configurations from the Boltzmann distribution of the two-dimensional Ising model. The project aims to test whether a GFlowNet can learn to generate configurations proportional to exp(−E/kT) and reproduce the ferromagnetic phase transition at the Onsager critical temperature T_c ≈ 2.269. I describe the validation infrastructure built around exact enumeration at small system sizes, the key training failure identified and resolved, and preliminary results at larger lattice sizes. The GFlowNet now produces qualitatively correct thermodynamic behavior near and above T_c, though low-temperature convergence remains an open problem.

---

## 1. Project Objective

The goal of this project is to train a GFlowNet to sample spin configurations of the 2D Ising model on an L×L square lattice with periodic boundary conditions, where each configuration x is drawn with probability proportional to the Boltzmann weight exp(−E(x)/T). The Hamiltonian is H = −Σ σ_i σ_j summed over nearest-neighbor pairs, with J = k = 1. If the learned sampler is accurate, thermodynamic observables computed from its samples — mean magnetization, energy, susceptibility, and specific heat — should reproduce the known phase transition, including the divergence of susceptibility near T_c.

## 2. Why This Problem Matters

The 2D Ising model is one of the most thoroughly studied systems in statistical mechanics, with an exact analytical solution for the infinite lattice. This makes it an ideal test bed for new sampling methods: the physics is well understood, so any failure of the sampler is unambiguously diagnosable. Traditional Markov Chain Monte Carlo (MCMC) methods sample the Boltzmann distribution effectively but suffer from critical slowing down near T_c and autocorrelation at low temperatures. GFlowNets offer a fundamentally different approach — they learn a generative policy that constructs samples in a single forward pass without sequential equilibration. If this works, it could eventually be applied to systems where MCMC mixing is prohibitively slow.

## 3. What I Built

The system consists of several components. The core module implements the Ising energy function and a convolutional GFlowNet policy network trained with the Trajectory Balance (TB) objective. The network assigns spins sequentially to each lattice site, producing a complete configuration in L² steps. The TB loss enforces the condition log Z + Σ log P_F(a_t | s_t) = log R(x), where R(x) = exp(−E(x)/T) is the Boltzmann reward. The learnable scalar log Z is trained jointly with the policy.

I also built a Metropolis-Hastings MCMC baseline for independent comparison and an exact enumeration module that computes all 2^(L²) configurations for small lattices. For L = 4, this is 65,536 states — small enough to sum over exhaustively, yielding exact values of the partition function, energy, magnetization, susceptibility, and specific heat at any temperature.

## 4. Validation Strategy

Rather than immediately running large experiments, I adopted a staged validation approach. The first stage validates the MCMC baseline against exact enumeration at L = 4, confirming that the reference method itself is trustworthy. The second stage validates the GFlowNet against the same exact results. Only after both stages pass do I proceed to larger lattice sizes, where exact enumeration is infeasible and validation must rely on qualitative physical expectations and comparison with MCMC.

This staged approach proved essential. It caught a serious training failure that would have been invisible in a larger system where no exact reference exists.

## 5. Main Technical Findings

The initial GFlowNet implementation failed the L = 4 exact benchmark completely. TB losses remained in the hundreds, and all observables were far from their exact values. Diagnostic analysis identified the primary bottleneck: the log Z parameter, which the TB objective must learn alongside the policy, was initialized at zero and trained at the same learning rate as the network weights. For an L = 4 system, the true log Z ranges from approximately 12 to 33 depending on temperature. Starting from zero, with gradient clipping throttling updates, log Z could not reach the correct scale in a reasonable number of training steps. This caused the TB loss to remain large, which in turn prevented the policy from receiving useful gradient signal.

I applied three targeted fixes. First, I gave log Z a separate, higher learning rate (100× the network rate) and excluded it from gradient clipping, allowing it to traverse the required distance quickly. Second, I replaced the batch-wide exploration coin flip with per-sample epsilon-greedy exploration, increasing within-batch trajectory diversity. Third, I initialized log Z to N·log 2, the high-temperature limit corresponding to a uniform distribution over all 2^N states. This provides a reasonable starting point at any temperature.

After these changes, the L = 4 GFlowNet passed the exact benchmark with observables generally within 5–10% of exact values, and TB losses dropped below 0.05.

## 6. Current Results

At L = 8 (64 spins), exact enumeration is infeasible (2^64 states). I adopted a staged approach, first running a three-temperature spot check at T = 1.0, 2.269, and 4.0 before committing to a full temperature sweep.

With the improved training (1000 steps, batch size 32), the results at L = 8 are:

- **T = 4.0 (high temperature):** TB loss 0.53, |M| = 0.21, E/N = −0.54. Physically reasonable — weak magnetization and moderate energy in the disordered phase.
- **T = 2.269 (near T_c):** TB loss 0.41, |M| = 0.82, E/N = −1.57, χ = 1.19, C_v = 1.24. The susceptibility peak appears at this temperature, consistent with the expected critical region. The elevated C_v is also consistent with enhanced energy fluctuations near the transition.
- **T = 1.0 (low temperature):** TB loss 30.5, |M| = 0.88, E/N = −1.59. The model is trending toward the correct behavior (|M| → 1, E/N → −2) but has not converged — the loss remains high and the log Z estimate is overshooting.

The susceptibility peak landing at T = 2.269 is an encouraging qualitative signal. The model has learned that fluctuations are largest in the critical region, which is the central physical feature of the phase transition.

## 7. Current Limitation

The main open problem is low-temperature convergence. At T = 1.0, the Boltzmann distribution is sharply peaked around the two ground states (all spins up or all spins down). The GFlowNet must learn a near-deterministic policy — assigning the same spin at every site with high probability — which requires the network to output very confident predictions at each of the 64 sequential steps. This is a harder learning problem than the high-temperature regime, where many configurations have comparable weight. The current training budget of 1000 steps is insufficient for the policy to converge at low T, even though log Z is approaching the correct value.

## 8. Next Steps

The immediate next step is to improve low-temperature convergence at L = 8, likely by increasing the training budget at low temperatures or introducing temperature-dependent training schedules. Once the three-temperature check passes at all temperatures, I will run a broader 11-point temperature sweep covering the range T = 0.8 to 4.0, with denser sampling near T_c. The GFlowNet observables will then be compared quantitatively against MCMC baseline results at the same lattice size. Only after that comparison is satisfactory will I attempt exploratory finite-size scaling analysis across multiple lattice sizes.

---

**Conclusion.**
This project has progressed from a naive implementation that failed basic validation to a partially validated prototype that reproduces qualitatively correct thermodynamic behavior near and above the critical temperature. The key contribution so far is not the GFlowNet results themselves, but the validation methodology: by building exact benchmarks first, I was able to diagnose and fix a training failure that would have been undetectable at larger system sizes. The model is not yet quantitatively reliable across all temperature regimes, but the trajectory — from complete failure, to diagnosed bottleneck, to targeted fix, to partial success — is promising. The remaining work is to close the low-temperature gap and establish quantitative agreement with MCMC across the full phase diagram.

---

## Meeting Summary

- Built exact enumeration benchmarks at L = 4 and used them to catch a critical GFlowNet training failure: the partition function estimate (log Z) was not converging due to poor initialization and insufficient learning rate.
- Applied three targeted fixes (separate log Z optimizer, per-sample exploration, physics-motivated initialization) that brought the L = 4 GFlowNet into agreement with exact results within 5–10%.
- At L = 8, the GFlowNet now shows qualitatively correct behavior near T_c (susceptibility peak at the right location) and at high temperature, but low-temperature convergence remains an open problem.
- The staged validation strategy (exact → MCMC → GFlowNet → spot check → sweep) has proven essential for catching errors early and building confidence incrementally.
- Next steps: fix low-T convergence, run a broader temperature sweep, compare against MCMC, and only then attempt finite-size scaling.
