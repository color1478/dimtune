"""Discrete-action Conservative Q-Learning (CQL) agent.

Loss = DQN TD loss + alpha * ( logsumexp_a Q(s,a) - Q(s, a_data) )

The conservative term suppresses Q over-estimation for actions that are
rare/absent in the offline data (Kumar et al., NeurIPS 2020) — which for
DimTune means: no risky extrapolation off the precomputed grid.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


if _HAS_TORCH:

    class QNet(nn.Module):
        def __init__(self, state_dim: int, n_actions: int, hidden: int = 256):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, n_actions),
            )

        def forward(self, s):  # noqa: D102
            return self.net(s)


class DiscreteCQLAgent:
    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        alpha: float = 1.0,       # conservatism strength
        gamma: float = 0.99,
        lr: float = 3e-4,
        tau: float = 0.005,       # target soft-update
        hidden: int = 256,
        device: str = "cpu",
        seed: int = 42,
    ):
        if not _HAS_TORCH:
            raise ImportError("DiscreteCQLAgent requires torch: pip install torch")
        torch.manual_seed(seed)
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden = hidden
        self.meta: dict = {}
        self.alpha = alpha
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)
        self.q = QNet(state_dim, n_actions, hidden).to(self.device)
        self.q_target = QNet(state_dim, n_actions, hidden).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)

    # ------------------------------------------------------------------
    def act(self, state: np.ndarray, mask: np.ndarray | None = None) -> int:
        """Greedy action; `mask` (bool, True=valid) drops no-op actions —
        see GridTuningEnv.action_mask()."""
        q = self.q_values(state)
        if mask is not None:
            q = np.where(mask, q, -np.inf)
        return int(np.argmax(q))

    def rank_actions(self, state: np.ndarray) -> np.ndarray:
        """Actions sorted by Q — top-k used for BO warm-start hybrid."""
        return np.argsort(-self.q_values(state))

    def q_values(self, state: np.ndarray) -> np.ndarray:
        """Q(s, ·) for one state. The studio ranks candidate configs by the
        state value V(s) = max_a Q(s, a) of standing on each of them."""
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32, device=self.device)
            return self.q(s.unsqueeze(0)).squeeze(0).cpu().numpy()

    # ------------------------------------------------------------------
    def update(self, batch) -> dict[str, float]:
        s, a, r, s2, done = batch
        s = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(a, dtype=torch.long, device=self.device)
        r = torch.as_tensor(r, dtype=torch.float32, device=self.device)
        s2 = torch.as_tensor(s2, dtype=torch.float32, device=self.device)
        done = torch.as_tensor(done, dtype=torch.float32, device=self.device)

        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.q_target(s2).max(dim=1).values
            target = r + self.gamma * (1.0 - done) * q_next
        td_loss = F.smooth_l1_loss(q_sa, target)

        # conservative penalty: push down out-of-data actions
        logsumexp = torch.logsumexp(self.q(s), dim=1)
        cql_loss = (logsumexp - q_sa).mean()

        loss = td_loss + self.alpha * cql_loss
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        # soft target update
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
                pt.mul_(1 - self.tau).add_(self.tau * p)

        return {"td_loss": td_loss.item(), "cql_loss": cql_loss.item()}

    # ------------------------------------------------------------------
    def train_offline(
        self,
        transitions: list[tuple[np.ndarray, int, float, np.ndarray, bool]],
        n_updates: int = 5000,
        batch_size: int = 256,
        seed: int = 42,
        log_every: int = 500,
    ) -> list[dict[str, float]]:
        rng = np.random.default_rng(seed)
        S = np.stack([t[0] for t in transitions])
        A = np.array([t[1] for t in transitions])
        R = np.array([t[2] for t in transitions], dtype=np.float32)
        S2 = np.stack([t[3] for t in transitions])
        D = np.array([t[4] for t in transitions], dtype=np.float32)

        logs = []
        for i in range(n_updates):
            idx = rng.integers(0, len(transitions), size=min(batch_size, len(transitions)))
            info = self.update((S[idx], A[idx], R[idx], S2[idx], D[idx]))
            if (i + 1) % log_every == 0:
                logs.append({"step": i + 1, **info})
        return logs

    def save(self, path: str, meta: dict | None = None) -> None:
        """Checkpoint = weights + the shapes and env settings they were trained
        under, so a v1 policy (22-dim state, 8 actions) fails loudly against the
        v2 env instead of producing garbage Q values."""
        torch.save({
            "format": 2,
            "state_dict": self.q.state_dict(),
            "state_dim": self.state_dim,
            "n_actions": self.n_actions,
            "hidden": self.hidden,
            "meta": meta or {},
        }, path)

    @staticmethod
    def read_checkpoint(path: str) -> dict:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not (isinstance(ckpt, dict) and ckpt.get("format") == 2):
            raise ValueError(
                f"{path}: v1 checkpoint (bare state_dict) — incompatible with the v2 "
                "state/action space. Retrain with scripts/train_cql.py.")
        return ckpt

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cpu") -> "DiscreteCQLAgent":
        ckpt = cls.read_checkpoint(path)
        agent = cls(ckpt["state_dim"], ckpt["n_actions"], hidden=ckpt["hidden"], device=device)
        agent.q.load_state_dict(ckpt["state_dict"])
        agent.q_target.load_state_dict(ckpt["state_dict"])
        agent.meta = ckpt["meta"]
        return agent

    def load(self, path: str) -> None:
        ckpt = self.read_checkpoint(path)
        if (ckpt["state_dim"], ckpt["n_actions"]) != (self.state_dim, self.n_actions):
            raise ValueError(
                f"{path}: trained for state_dim={ckpt['state_dim']}, "
                f"n_actions={ckpt['n_actions']}; this agent has "
                f"{self.state_dim}/{self.n_actions}. Retrain the policy.")
        self.q.load_state_dict(ckpt["state_dict"])
        self.q_target.load_state_dict(ckpt["state_dict"])
        self.meta = ckpt["meta"]
