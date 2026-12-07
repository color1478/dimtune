import numpy as np
import pytest

from dimtune.rl.portfolio import Prior, portfolio_search


class FakeGrid:
    def __init__(self, r):
        self.r = np.asarray(r, dtype=float)

    def rewards(self, w):
        return self.r

    def quality(self, w):
        return (self.r - self.r.min()) / (self.r.max() - self.r.min())


def test_portfolio_covers_different_sources_and_never_revisits():
    prior = Prior([FakeGrid([1, 0, .8, 0]), FakeGrid([1, 0, .8, 0]), FakeGrid([0, 1, 0, .1])], {})
    order = portfolio_search(prior, np.zeros(4), budget=4)
    assert order[:2] == [0, 1]          # second pick fills the gap, not the runner-up
    assert sorted(order) == [0, 1, 2, 3]


def test_search_v3_never_revisits():
    pytest.importorskip("torch")
    from dimtune.rl import pick

    n = len(pick.CONFIG_ENC)
    rng = np.random.default_rng(0)
    prior = Prior([FakeGrid(rng.random(n)) for _ in range(3)], {})
    order = pick.search(pick.Scorer(), prior, {}, rng.random(n), budget=12, warm=3)
    assert len(set(order)) == 12
    assert order[:3] == portfolio_search(prior, np.zeros(n), 3)
