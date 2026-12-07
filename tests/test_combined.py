import numpy as np
import pytest

pytest.importorskip("torch")

from dimtune.rl.combined import combined_search  # noqa: E402
from dimtune.rl.env import all_configs  # noqa: E402
from dimtune.rl.pick import Scorer  # noqa: E402
from dimtune.rl.portfolio import Prior  # noqa: E402

from test_portfolio import FakeGrid  # noqa: E402

N = len(all_configs())


def test_stages_no_revisit_and_stopping():
    rng = np.random.default_rng(0)
    prior = Prior([FakeGrid(rng.random(N)) for _ in range(3)], {})
    rewards, cost, called = rng.random(N), np.ones(N), []

    def evaluate(i):
        called.append(i)
        return rewards[i]

    hist = combined_search(Scorer(), prior, {}, evaluate, cost)
    assert [h["stage"] for h in hist] == ["portfolio"] * 3 + ["rl"] * 2
    assert called == [h["config"] for h in hist] and len(set(called)) == 5
    assert len(combined_search(Scorer(), prior, {}, evaluate, cost, lam=10.0)) == 1
