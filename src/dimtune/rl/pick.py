"""RL v3: the action is "which unvisited config to evaluate next".

v2 walked the grid one step at a time and spent half its budget on revisits.
Here every config is reachable in one action and visited ones are masked.
One network scores each candidate from features of (candidate, history, w), so
nothing is tied to a particular dataset and no meta-features are used.

Offline CQL / double DQN. Training episodes run on a source dataset whose own
scores are removed from the prior (otherwise the features contain the answer).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..dr.methods import DR_METHODS
from ..metrics.quality import METRIC_NAMES
from .env import all_configs
from .portfolio import Prior
from .state import encode_config


def _config_table() -> tuple[np.ndarray, np.ndarray]:
    configs = all_configs()
    enc = np.stack([encode_config(m, p) for m, p in configs])
    method = np.array([DR_METHODS.index(m) for m, _ in configs])
    return enc, method


CONFIG_ENC, CONFIG_METHOD = _config_table()
N_FEATURES = CONFIG_ENC.shape[1] + len(METRIC_NAMES) + 11


def features(prior: Prior, w: dict, visited: list[int], observed: list[float],
             step_frac: float) -> np.ndarray:
    """(configs, N_FEATURES) description of every candidate in this state."""
    n = len(CONFIG_ENC)
    n_src = len(prior.Q)
    uni = np.full(n_src, 1.0 / n_src)
    sim = prior.similarity(visited, observed)
    pred = np.zeros(n)          # predicted reward minus current best, in grid spreads
    same_n = np.zeros(n)        # evaluations already spent on the candidate's method
    same_best = np.zeros(n)     # that method's best minus overall best
    if visited:
        obs = np.asarray(observed)
        spread = float(sim @ prior.R.std(1)) + 1e-8
        offset = obs.mean() - prior.R[:, visited].mean(1)          # per source
        pred = np.clip((sim @ (prior.R + offset[:, None]) - obs.max()) / spread, -5, 5)
        vm = CONFIG_METHOD[visited]
        for m in range(len(DR_METHODS)):
            hit = vm == m
            if hit.any():
                same_n[CONFIG_METHOD == m] = hit.sum() / 10.0
                same_best[CONFIG_METHOD == m] = np.clip((obs[hit].max() - obs.max()) / spread, -5, 5)
    mean_q = sim @ prior.Q
    cols = [
        uni @ prior.Q, mean_q, np.sqrt(sim @ (prior.Q - mean_q) ** 2),
        prior.gain(visited, uni), prior.gain(visited, sim),
        pred, same_n, same_best, (same_n > 0).astype(float),
        np.full(n, step_frac), np.full(n, min(len(visited), 10) / 10.0),
    ]
    wv = np.tile([w.get(m, 0.0) for m in METRIC_NAMES], (n, 1))
    return np.concatenate([CONFIG_ENC, wv, np.stack(cols, 1)], 1).astype(np.float32)


def collect(grids: dict, episodes: int = 200, horizon: int = 10,
            random_state: int = 0) -> list[tuple]:
    """Offline transitions (F, a, r, F2, mask2, done) from the source grids.

    Behaviour policy: per step, 50% adaptive-portfolio pick, 20% a top-gain
    candidate, 30% uniform random — good trajectories plus coverage."""
    rng = np.random.default_rng(random_state)
    n = len(CONFIG_ENC)
    out = []
    for name, grid in grids.items():
        sources = [g for other, g in grids.items() if other != name]
        for _ in range(episodes):
            w = dict(zip(METRIC_NAMES, rng.dirichlet(np.ones(len(METRIC_NAMES))).tolist()))
            prior = Prior(sources, w)
            R, Q = grid.rewards(w), grid.quality(w)
            visited: list[int] = []
            F = features(prior, w, visited, [], 0.0)
            best = 0.0
            for t in range(horizon):
                free = np.ones(n, dtype=bool)
                free[visited] = False
                u = rng.random()
                if u < 0.5:
                    a = prior.next_config(visited, [R[i] for i in visited])
                elif u < 0.7:
                    gain = np.where(free, prior.gain(visited, np.full(len(prior.Q), 1 / len(prior.Q))), -1)
                    a = int(rng.choice(np.argsort(-gain)[:8]))
                else:
                    a = int(rng.choice(np.flatnonzero(free)))
                visited.append(a)
                free[a] = False
                r = max(0.0, float(Q[a]) - best)
                best = max(best, float(Q[a]))
                F2 = features(prior, w, visited, [R[i] for i in visited], (t + 1) / horizon)
                out.append((F, a, r, F2, free, t + 1 == horizon))
                F = F2
    return out


class Scorer(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEATURES, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, f):  # (..., configs, features) -> (..., configs)
        return self.net(f).squeeze(-1)


def train(transitions: list[tuple], updates: int = 4000, alpha: float = 0.1,
          gamma: float = 0.9, lr: float = 1e-3, batch: int = 64, tau: float = 0.01,
          seed: int = 0) -> Scorer:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    F, A, R, F2, M2, D = (np.stack([t[i] for t in transitions]) for i in range(6))
    F, F2 = torch.from_numpy(F), torch.from_numpy(F2)
    A, M2 = torch.from_numpy(A).long(), torch.from_numpy(M2)
    R, D = torch.from_numpy(R.astype(np.float32)), torch.from_numpy(D.astype(np.float32))
    q, target = Scorer(), Scorer()
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    for _ in range(updates):
        i = torch.from_numpy(rng.integers(0, len(transitions), size=batch))
        qs = q(F[i])
        qa = qs.gather(1, A[i, None]).squeeze(1)
        with torch.no_grad():
            nxt = q(F2[i]).masked_fill(~M2[i], -torch.inf).argmax(1, keepdim=True)
            y = R[i] + gamma * (1 - D[i]) * target(F2[i]).gather(1, nxt).squeeze(1)
        # visited configs (those no longer free before action a) are not choosable
        free = M2[i].scatter(1, A[i, None], True)
        conservative = (torch.logsumexp(qs.masked_fill(~free, -torch.inf), 1) - qa).mean()
        loss = nn.functional.smooth_l1_loss(qa, y) + alpha * conservative
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
        opt.step()
        with torch.no_grad():
            for p, pt in zip(q.parameters(), target.parameters()):
                pt.lerp_(p, tau)
    return q.eval()


def search(model: Scorer, prior: Prior, w: dict, rewards: np.ndarray, budget: int,
           warm: int = 0, horizon: int = 10) -> list[int]:
    """Visit order on a new dataset; the first `warm` picks follow the portfolio."""
    visited: list[int] = []
    for t in range(min(budget, len(rewards))):
        if t < warm:
            visited.append(prior.next_config(visited))
            continue
        F = features(prior, w, visited, [float(rewards[i]) for i in visited],
                     min(t / horizon, 1.0))
        with torch.no_grad():
            q = model(torch.from_numpy(F)).numpy()
        q[visited] = -np.inf
        visited.append(int(np.argmax(q)))
    return visited
