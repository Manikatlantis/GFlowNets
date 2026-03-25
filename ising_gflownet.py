"""
ising_gflownet.py
-----------------
Core module: 2D Ising model physics + GFlowNet policy + training loop.

The GFlowNet learns to sample spin configurations from the Boltzmann
distribution P(x) ∝ exp(-H(x)/kT) using Trajectory Balance (TB) training.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


# ─────────────────────────────────────────────
# 1.  Ising Model Physics
# ─────────────────────────────────────────────

def energy(config, L):
    """
    Compute Hamiltonian H = -J Σ_{<i,j>} σ_i σ_j  (J=1, k=1).

    Parameters
    ----------
    config : array-like, shape (L*L,)
        Spin configuration with values +1 or -1.
    L : int
        Lattice side length.

    Returns
    -------
    float
        Total energy of the configuration.
    """
    c = np.asarray(config, dtype=np.float32).reshape(L, L)
    E = -np.sum(c * np.roll(c, -1, axis=1))   # horizontal bonds
    E -= np.sum(c * np.roll(c, -1, axis=0))    # vertical bonds
    return float(E)


def energy_batch(configs, L):
    """
    Vectorised energy for a batch of configurations.

    Parameters
    ----------
    configs : array-like, shape (B, L*L)
        Batch of spin configurations.
    L : int
        Lattice side length.

    Returns
    -------
    np.ndarray, shape (B,)
        Energy of each configuration.
    """
    c = np.asarray(configs, dtype=np.float32).reshape(-1, L, L)
    E = -np.sum(c * np.roll(c, -1, axis=2), axis=(1, 2))
    E -= np.sum(c * np.roll(c, -1, axis=1), axis=(1, 2))
    return E


def magnetization(config):
    """
    Mean absolute magnetization per site: |M| = |Σ σ_i| / N.

    Parameters
    ----------
    config : array-like, shape (L*L,)

    Returns
    -------
    float
    """
    return float(np.abs(np.mean(config)))


def boltzmann_log_reward(config, L, T):
    """
    Log-reward for a terminal configuration: log R(x) = -E(x) / T.

    Since R(x) = exp(-βE) and β = 1/T (k=1, J=1), log R = -E/T.

    Parameters
    ----------
    config : array-like, shape (L*L,)
    L : int
    T : float
        Temperature.

    Returns
    -------
    float
    """
    return -energy(config, L) / T


# ─────────────────────────────────────────────
# 2.  GFlowNet Policy Network
# ─────────────────────────────────────────────

class IsingGFlowNet(nn.Module):
    """
    Convolutional policy network for the Ising GFlowNet.

    Input encoding (4 channels per site):
        ch0 — is_up    : 1 if spin is +1
        ch1 — is_down  : 1 if spin is -1
        ch2 — is_empty : 1 if site not yet assigned
        ch3 — cursor   : 1 only at the site currently being assigned

    Output: log P(spin_up), log P(spin_down) via log_softmax.
    Also holds a learnable scalar log_Z (log partition function estimate).
    """

    def __init__(self, L, hidden_dim=128):
        super().__init__()
        self.L = L
        self.N = L * L

        # Conv encoder: 4 input channels, captures local neighbourhood
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32,  kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        )

        conv_flat = 64 * L * L
        self.mlp = nn.Sequential(
            nn.Linear(conv_flat, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 2),           # logits: [spin+1, spin-1]
        )

        # Learnable log Z — trained jointly with the policy.
        # Initialized to N·log(2), the log of the number of states.
        # This is the high-temperature (T→∞) limit where all configs
        # are equally likely, giving a reasonable entropy-scale starting
        # point that reduces the initial gap to the true log Z at any
        # finite T.  (The true log Z is always ≥ N·log(2) − |E_max|/T.)
        self.log_Z = nn.Parameter(torch.tensor(float(self.N * np.log(2))))

    def forward(self, partial_config, current_site):
        """
        Parameters
        ----------
        partial_config : torch.Tensor, shape (B, L*L)
            Current partial spin assignment; 0=empty, +1=up, -1=down.
        current_site : int
            Linear index (0 … L²-1) of the site being assigned this step.

        Returns
        -------
        torch.Tensor, shape (B, 2)
            log P([spin_up, spin_down]) for the current site.
        """
        B, L = partial_config.shape[0], self.L

        is_up    = (partial_config ==  1).float().reshape(B, 1, L, L)
        is_down  = (partial_config == -1).float().reshape(B, 1, L, L)
        is_empty = (partial_config ==  0).float().reshape(B, 1, L, L)

        cursor = torch.zeros(B, 1, L, L, device=partial_config.device)
        cursor[:, 0, current_site // L, current_site % L] = 1.0

        x = torch.cat([is_up, is_down, is_empty, cursor], dim=1)  # (B,4,L,L)
        x = self.conv(x).reshape(B, -1)
        logits = self.mlp(x)                                        # (B, 2)
        return F.log_softmax(logits, dim=-1)


# ─────────────────────────────────────────────
# 3.  Training
# ─────────────────────────────────────────────

def train_gflownet(
    L,
    T,
    n_steps=300,
    batch_size=16,
    hidden_dim=128,
    lr=1e-3,
    epsilon_start=0.3,
    epsilon_end=0.05,
    device=None,
    verbose=False,
):
    """
    Train a GFlowNet for a single temperature T using Trajectory Balance.

    The training procedure:
      1. Sample B complete trajectories using the current forward policy
         with ε-greedy exploration (no gradient tracking).
      2. Re-run the same trajectories through the network *with* gradient
         to build the differentiable log P_F sum.
      3. Minimise TB loss = mean( (log_Z + Σ log P_F - log R)² ).
      4. Clip gradients and update with Adam.
      5. Linearly anneal ε from epsilon_start → epsilon_end.

    Parameters
    ----------
    L : int
    T : float
    n_steps : int
    batch_size : int
    hidden_dim : int
    lr : float
    epsilon_start, epsilon_end : float
    device : torch.device or None
    verbose : bool

    Returns
    -------
    model : IsingGFlowNet
    losses : list[float]
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = IsingGFlowNet(L, hidden_dim).to(device)

    # log_Z gets a separate, higher learning rate.  The TB loss is
    # (log_Z + Σ log_PF − log_R)², so log_Z must traverse a distance
    # of ~N·log(2) from its initial value of 0 to reach the correct
    # partition function.  At lr=1e-3 with gradient clipping this is
    # far too slow.  A higher LR for this single scalar lets it track
    # the reward scale while the policy learns at its own pace.
    network_params = list(model.conv.parameters()) + list(model.mlp.parameters())
    optimizer = torch.optim.Adam([
        {"params": network_params, "lr": lr},
        {"params": [model.log_Z], "lr": lr * 100},
    ])

    N = L * L
    site_order = list(range(N))   # fixed sequential ordering
    losses = []

    pbar = tqdm(range(n_steps), desc=f"T={T:.2f}", leave=False) if verbose else range(n_steps)

    for step in pbar:
        epsilon = epsilon_start - (epsilon_start - epsilon_end) * step / max(n_steps - 1, 1)

        # ── Phase 1: sample actions with no gradient ──────────────────
        model.eval()
        partial = torch.zeros(batch_size, N, device=device)
        sampled_actions = torch.zeros(batch_size, N, dtype=torch.long, device=device)

        with torch.no_grad():
            for site in site_order:
                log_probs = model(partial, site)   # (B, 2)

                # Per-sample ε-greedy: each trajectory independently
                # decides whether to explore at this site.  This gives
                # much higher within-batch diversity than the previous
                # all-or-nothing approach, where a single coin flip
                # made every trajectory explore (or not) in lockstep.
                policy_actions = torch.multinomial(log_probs.exp(), 1).squeeze(1)
                random_actions = torch.randint(0, 2, (batch_size,), device=device)
                explore_mask = torch.rand(batch_size, device=device) < epsilon
                actions = torch.where(explore_mask, random_actions, policy_actions)

                sampled_actions[:, site] = actions
                spins = torch.where(
                    actions == 0,
                    torch.ones(batch_size, device=device),
                    -torch.ones(batch_size, device=device),
                )
                partial[:, site] = spins

        final_configs = partial.clone()

        # ── Compute log rewards (numpy, no grad) ──────────────────────
        configs_np = final_configs.cpu().numpy()
        log_rewards = torch.tensor(
            [boltzmann_log_reward(c, L, T) for c in configs_np],
            dtype=torch.float32,
            device=device,
        )

        # ── Phase 2: re-run with gradient ─────────────────────────────
        model.train()
        partial = torch.zeros(batch_size, N, device=device)
        log_pf_sum = torch.zeros(batch_size, device=device)

        for site in site_order:
            log_probs = model(partial, site)   # (B, 2) — has gradient
            actions   = sampled_actions[:, site]
            log_pf_sum = log_pf_sum + log_probs[torch.arange(batch_size), actions]

            spins = torch.where(
                actions == 0,
                torch.ones(batch_size, device=device),
                -torch.ones(batch_size, device=device),
            )
            partial[:, site] = spins.detach()

        # ── TB loss and optimiser step ─────────────────────────────────
        tb_error = model.log_Z + log_pf_sum - log_rewards
        loss = (tb_error ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        # Clip only the network parameters.  log_Z is a single scalar
        # that needs to move fast; including it in the global norm
        # budget would throttle it because the network gradients
        # dominate the norm.
        torch.nn.utils.clip_grad_norm_(network_params, max_norm=1.0)
        optimizer.step()

        losses.append(loss.item())

    return model, losses


# ─────────────────────────────────────────────
# 4.  Evaluation
# ─────────────────────────────────────────────

def evaluate_gflownet(model, L, T, n_samples=200, device=None):
    """
    Sample configurations from the trained model (ε=0) and compute
    thermodynamic observables.

    Observables returned:
        mean_mag   — mean |M| per site
        mean_energy — mean E/N
        chi        — magnetic susceptibility N·Var(|M|)/T
        cv         — specific heat Var(E)/(T²·N)
        log_Z      — current model.log_Z value

    Parameters
    ----------
    model : IsingGFlowNet
    L : int
    T : float
    n_samples : int
    device : torch.device or None

    Returns
    -------
    dict
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    N = L * L
    model.eval()

    chunk = min(n_samples, 64)
    n_batches = (n_samples + chunk - 1) // chunk

    all_mags, all_energies, all_configs = [], [], []

    with torch.no_grad():
        for _ in range(n_batches):
            B = min(chunk, n_samples - len(all_mags))
            partial = torch.zeros(B, N, device=device)

            for site in range(N):
                log_probs = model(partial, site)
                actions = torch.multinomial(log_probs.exp(), 1).squeeze(1)
                spins = torch.where(
                    actions == 0,
                    torch.ones(B, device=device),
                    -torch.ones(B, device=device),
                )
                partial[:, site] = spins

            configs_np = partial.cpu().numpy()
            all_configs.append(configs_np)
            all_mags.extend([magnetization(c) for c in configs_np])
            all_energies.extend([energy(c, L) for c in configs_np])

    mags     = np.array(all_mags[:n_samples])
    energies = np.array(all_energies[:n_samples])

    mean_mag    = float(np.mean(mags))
    mean_energy = float(np.mean(energies) / N)
    chi         = float(N * np.var(mags) / T)
    cv          = float(np.var(energies) / (T ** 2 * N))

    return {
        "mean_mag":    mean_mag,
        "mean_energy": mean_energy,
        "chi":         chi,
        "cv":          cv,
        "log_Z":       float(model.log_Z.item()),
        "configs":     np.concatenate(all_configs)[:n_samples],
    }
