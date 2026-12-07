"""LODO check of the combined pipeline, and training of the deployable scorer.

Uses the RL v3 LODO checkpoints (run evaluate_v3.py first) and the stop-rule
results of evaluate_cost.py as the reference.

    python scripts/evaluate_combined.py
      -> experiments/COMBINED_REPORT.md, models/pick_final_s{0,1,2}.pt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from dimtune.cache import EmbeddingCache
from dimtune.data import load_dataset
from dimtune.eval import GridView
from dimtune.rl import pick
from dimtune.rl.combined import combined_search, load_scorer
from dimtune.rl.cost import relative_costs
from dimtune.rl.portfolio import Prior, portfolio_search

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_intent import SENTENCES  # noqa: E402
from evaluate_lodo import ALL_DATASETS, INTENT_PROFILES  # noqa: E402
from dimtune.intent import RuleBasedExtractor  # noqa: E402

SEEDS = [0, 1, 2]
LAMBDAS = [0.002, 0.005, 0.01, 0.02]


def main() -> None:
    torch.set_num_threads(4)
    cache = EmbeddingCache("cache_store")
    grids, costs, secs = {}, {}, {}
    for n in ALL_DATASETS:
        grids[n] = GridView(load_dataset(n), cache)
        raw = np.array([cache.get(n, m, p)["elapsed_sec"] for m, p in grids[n].configs])
        costs[n] = relative_costs(raw)
        secs[n] = costs[n] * np.median(raw)
    rule = RuleBasedExtractor()
    extracted = {i: [rule.extract(s) for s in sents] for i, sents in SENTENCES.items()}

    rows: dict = {}    # rows[(mode, label)] -> per-cell [utility, quality, evals, seconds]
    for holdout in ALL_DATASETS:
        src = [n for n in ALL_DATASETS if n != holdout]
        cost = np.mean([costs[n] for n in src], 0)
        agents = [load_scorer(f"models/lodo_v3/pick_no_{holdout}_a1.0_s{s}.pt") for s in SEEDS]
        grid = grids[holdout]
        for intent, w_true in INTENT_PROFILES.items():
            q = grid.quality(w_true)

            def measure(order, R, lam):
                quality = float(q[max(order, key=lambda i: R[i])])
                utility = quality - (lam or 0.0) * float(costs[holdout][order].sum())
                return [utility, quality, len(order), float(secs[holdout][order].sum())]

            for mode, w_hats in (("진짜 의도", [w_true]), ("규칙 추출", extracted[intent])):
                acc: dict = {}
                for w in w_hats:
                    prior, R = Prior([grids[n] for n in src], w), grid.rewards(w)
                    for lam in [None, *LAMBDAS]:
                        for agent in agents:
                            hist = combined_search(agent, prior, w, lambda i: R[i], cost, lam,
                                                   **({} if lam is None else {"max_evals": 15}))
                            acc.setdefault(f"lam={lam}", []).append(
                                measure([h["config"] for h in hist], R, lam))
                    acc.setdefault("portfolio-5", []).append(
                        measure(portfolio_search(prior, R, 5), R, None))
                for label, vals in acc.items():
                    rows.setdefault((mode, label), []).append(np.mean(vals, 0))
        print(holdout, "done", flush=True)

    ref = json.loads(Path("experiments/cost_results.json").read_text(encoding="utf-8"))["results"]
    L = ["# 권장 구성: 포트폴리오 3회 → RL v3 2회 (LODO)", "",
         "- 9 holdout × 4 의도, RL 시드 3개 평균. API에는 연결하지 않음",
         "- RL v3의 alpha=1.0은 v3 결과를 본 뒤 고른 값",
         "- 기본값: 정지 없이 5회. 정지 규칙(λ)은 선택 기능이며 최대 15회", ""]
    for mode in ("진짜 의도", "규칙 추출"):
        L += [f"## {mode}", "", "### 기본값: 정지 없이 5회", "", "| 방법 | 품질 |", "|---|---|",
              f"| 포트폴리오 | {np.mean(rows[mode, 'portfolio-5'], 0)[1]:.3f} |",
              f"| 포트폴리오 3회 + RL v3 | {np.mean(rows[mode, 'lam=None'], 0)[1]:.3f} |", "",
              "### 선택 기능: 정지 규칙 적용", "",
              "| λ | 효용 | 품질 | 평가 수 | 초 | 규칙만(gain stop) 효용 / 품질 / 평가 수 |",
              "|---|---|---|---|---|---|"]
        for lam in LAMBDAS:
            u, qual, n, s = np.mean(rows[mode, f"lam={lam}"], 0)
            other = "—"
            if mode == "진짜 의도":
                ru, rq, rn, _ = np.mean(list(ref[str(lam)]["gain stop"].values()), 0)
                other = f"{ru:.3f} / {rq:.3f} / {rn:.1f}"
            L.append(f"| {lam} | {u:.3f} | {qual:.3f} | {n:.1f} | {s:.1f} | {other} |")
        L.append("")
    report = "\n".join(L) + "\n"
    Path("experiments/COMBINED_REPORT.md").write_text(report, encoding="utf-8")
    print(report)

    for seed in SEEDS:    # deployable scorers: trained on every cached dataset
        model = pick.train(pick.collect(grids, random_state=seed), alpha=1.0, seed=seed)
        torch.save(model.state_dict(), f"models/pick_final_s{seed}.pt")
    print("saved models/pick_final_s*.pt")


if __name__ == "__main__":
    main()
