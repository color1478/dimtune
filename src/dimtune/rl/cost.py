"""RL v4: cost-aware search with a STOP action.

    utility = quality(best visited) - lam * (summed cost of the visited configs)

Cost 1 = the median config of that dataset. The policy never sees the new
dataset's costs: it plans with the mean relative cost on the source datasets.

STOP is worth exactly 0, so it is not learned: stop when no unvisited config
has a positive Q. With `residual=True` the network only corrects the one-step
heuristic `expected gain - lam * expected cost`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..metrics.quality import METRIC_NAMES
from .env import all_configs
from .pick import N_FEATURES, features
from .portfolio import Prior

HORIZON = 15
SCALE = 10.0                      # utilities are ~0.01; scaled for the TD loss
LAMBDA_RANGE = (0.001, 0.05)
N_COST_FEATURES = N_FEATURES + 5


def relative_costs(seconds: np.ndarray) -> np.ndarray:
    """Seconds per config -> cost in units of the dataset's median config.

    The first UMAP run of each precompute carried numba compile time (e.g. 59 s
    cached vs 5 s re-timed), so UMAP times above 2.5x its median are replaced."""
    t = np.asarray(seconds, dtype=np.float64).copy()
    umap = np.array([m == "umap" for m, _ in all_configs()])
    med = np.median(t[umap])
    t[umap & (t > 2.5 * med)] = med
    return t / np.median(t)


def heuristic(prior: Prior, cost: np.ndarray, lam: float, visited: list[int],
              observed: list[float] | None = None, margin: float = 1.0) -> np.ndarray:
    """Expected quality gain minus margin * lam * expected cost, per config."""
    n = len(prior.Q)
    sim = np.full(n, 1 / n) if observed is None else prior.similarity(visited, observed)
    h = prior.gain(visited, sim) - margin * lam * cost
    h[visited] = -np.inf
    return h


def state(prior: Prior, cost: np.ndarray, lam: float, w: dict, visited: list[int],
          observed: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """(per-config features, per-config residual base)."""
    F = features(prior, w, visited, observed, len(visited) / HORIZON)
    h = heuristic(prior, cost, lam, visited)
    h = np.where(np.isfinite(h), h, 0.0) * SCALE
    extra = np.stack([
        cost, lam * cost * SCALE, h,
        np.full(len(cost), np.log10(lam) + 2.0),
        np.full(len(cost), lam * cost[visited].sum() * SCALE),
    ], 1)
    return np.concatenate([F, extra], 1).astype(np.float32), h.astype(np.float32)


def collect(grids: dict, costs: dict, episodes: int = 200, random_state: int = 0) -> list[tuple]:
    """(F, base, a, r, F2, base2, free2, last) from the source datasets only."""
    rng = np.random.default_rng(random_state)
    out = []
    for name, grid in grids.items():
        others = [o for o in grids if o != name]
        cost = np.mean([costs[o] for o in others], 0)
        n = len(cost)
        for _ in range(episodes):
            w = dict(zip(METRIC_NAMES, rng.dirichlet(np.ones(len(METRIC_NAMES))).tolist()))
            lam = float(np.exp(rng.uniform(*np.log(LAMBDA_RANGE))))
            prior = Prior([grids[o] for o in others], w)
            R, Q = grid.rewards(w), grid.quality(w)
            visited: list[int] = []
            F, base = state(prior, cost, lam, w, visited, [])
            best_r, best_q = -np.inf, 0.0
            length = int(rng.integers(4, HORIZON + 1))
            for t in range(length):
                u = rng.random()
                free = np.ones(n, dtype=bool)
                free[visited] = False
                if u < 0.6:
                    obs = [R[i] for i in visited] if u < 0.3 else None
                    a = int(np.argmax(heuristic(prior, cost, lam, visited, obs)))
                elif u < 0.8:
                    top = np.argsort(-heuristic(prior, cost, lam, visited))[:8]
                    a = int(rng.choice(top))
                else:
                    a = int(rng.choice(np.flatnonzero(free)))
                visited.append(a)
                free[a] = False
                # same rule as evaluation: the kept config is the best *raw* reward
                r = -lam * costs[name][a]
                if R[a] > best_r:
                    r += Q[a] - best_q
                    best_r, best_q = R[a], Q[a]
                F2, base2 = state(prior, cost, lam, w, visited, [R[i] for i in visited])
                # a cut-off walk is not a terminal state; only the horizon is
                out.append((F, base, a, np.float32(r * SCALE), F2, base2, free, t + 1 == HORIZON))
                F, base = F2, base2
    return out


class CostScorer(nn.Module):
    def __init__(self, residual: bool = True, hidden: int = 64):
        super().__init__()
        self.residual = residual
        self.net = nn.Sequential(nn.Linear(N_COST_FEATURES, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        if residual:      # start exactly at the heuristic
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, f, base):
        q = self.net(f).squeeze(-1)
        return q + base if self.residual else q


def train(transitions: list[tuple], residual: bool = True, alpha: float = 1.0,
          updates: int = 4000, lr: float = 1e-3, batch: int = 64, tau: float = 0.01,
          seed: int = 0) -> CostScorer:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    F, B, A, R, F2, B2, M2, D = (torch.from_numpy(np.stack([t[i] for t in transitions]))
                                 for i in range(8))
    q, target = CostScorer(residual), CostScorer(residual)
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    for _ in range(updates):
        i = torch.from_numpy(rng.integers(0, len(transitions), size=batch))
        qs = q(F[i], B[i])
        qa = qs.gather(1, A[i, None]).squeeze(1)
        with torch.no_grad():
            nxt = q(F2[i], B2[i]).masked_fill(~M2[i], -torch.inf).argmax(1, keepdim=True)
            v = target(F2[i], B2[i]).gather(1, nxt).squeeze(1).clamp(min=0.0)   # or STOP
            y = R[i] + (~D[i]) * v                                            # gamma = 1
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


def search(model: CostScorer, prior: Prior, cost: np.ndarray, lam: float, w: dict,
           rewards: np.ndarray) -> list[int]:
    """Visit order including the STOP decision (at least one config is run)."""
    visited: list[int] = []
    while len(visited) < HORIZON:
        F, base = state(prior, cost, lam, w, visited, [float(rewards[i]) for i in visited])
        with torch.no_grad():
            q = model(torch.from_numpy(F), torch.from_numpy(base)).numpy()
        q[visited] = -np.inf
        a = int(np.argmax(q))
        if visited and q[a] <= 0.0:
            break
        visited.append(a)
    return visited
