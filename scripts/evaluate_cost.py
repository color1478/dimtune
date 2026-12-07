"""LODO evaluation of cost-aware search: RL v4 vs stop rules.

Primary model (fixed before running): residual, alpha=1.0.
Success: it beats the "gain stop" rule by >= 0.01 utility at lam = .005, .01,
.02, improving on most of the 9 datasets. Rule parameters are chosen on the
source datasets only (inner leave-one-out).

    python scripts/evaluate_cost.py   ->  experiments/COST_REPORT.md, cost_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dimtune.cache import EmbeddingCache
from dimtune.data import load_dataset
from dimtune.eval import GridView
from dimtune.rl import cost as C
from dimtune.rl.portfolio import Prior

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_lodo import ALL_DATASETS, INTENT_PROFILES  # noqa: E402

LAMBDAS = [0.002, 0.005, 0.01, 0.02, 0.05]
TARGET_LAMBDAS = [0.005, 0.01, 0.02]
PRIMARY = "RL residual a=1.0"
VARIANTS = {PRIMARY: (True, 1.0), "RL residual a=0.1": (True, 0.1),
            "RL residual a=0.0": (True, 0.0),
            "RL plain a=0.1": (False, 0.1), "RL plain a=0.0": (False, 0.0)}
ORDERS = ("plain", "ratio", "diff", "adaptive")
RULES = {
    "fixed-k": [("fixed", o, k) for o in ("plain", "ratio", "diff") for k in range(1, C.HORIZON + 1)],
    "patience stop": [("patience", o, p) for o in ORDERS for p in (1, 2, 3, 4, 6)],
    "gain stop": [("gain", o, m) for o in ("diff", "adaptive", "plain", "ratio")
                  for m in (0, .25, .5, 1, 2)],
}


def rule_order(prior, cost, lam, rewards, rule) -> list[int]:
    kind, order, par = rule
    n = len(prior.Q)
    visited: list[int] = []
    best, miss = -np.inf, 0
    while len(visited) < C.HORIZON:
        sim = (prior.similarity(visited, [rewards[i] for i in visited])
               if order == "adaptive" else np.full(n, 1 / n))
        gain = prior.gain(visited, sim) + 1e-6 * (sim @ prior.Q)
        if order == "ratio":
            score = gain / np.maximum(cost, .05)
        elif order in ("diff", "adaptive"):
            score = gain - lam * cost
        else:
            score = gain.copy()
        score[visited] = -np.inf
        a = int(np.argmax(score))
        if kind == "gain" and visited and gain[a] - par * lam * cost[a] < 0:
            break
        visited.append(a)
        miss = 0 if rewards[a] > best else miss + 1
        best = max(best, rewards[a])
        if (kind == "fixed" and len(visited) == par) or (kind == "patience" and miss >= par):
            break
    return visited


def outcome(order, q, rewards, true_cost, seconds, lam) -> list[float]:
    quality = float(q[max(order, key=lambda i: rewards[i])])
    spent = float(true_cost[order].sum())
    return [quality - lam * spent, quality, len(order), float(seconds[order].sum())]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--out", default="experiments")
    args = ap.parse_args()
    torch.set_num_threads(4)
    models = Path("models/lodo_v4")
    models.mkdir(parents=True, exist_ok=True)

    cache = EmbeddingCache("cache_store")
    grids, costs, secs = {}, {}, {}
    for n in ALL_DATASETS:
        grids[n] = GridView(load_dataset(n), cache)
        raw = np.array([cache.get(n, m, p)["elapsed_sec"] for m, p in grids[n].configs])
        costs[n] = C.relative_costs(raw)
        secs[n] = costs[n] * np.median(raw)

    res: dict = {}      # res[lam][method][cell] = [utility, quality, evals, seconds]
    t0 = time.time()
    for holdout in ALL_DATASETS:
        src = [n for n in ALL_DATASETS if n != holdout]
        mean_cost = np.mean([costs[n] for n in src], 0)
        agents = {}
        for seed in args.seeds:
            trans = C.collect({n: grids[n] for n in src}, costs, args.episodes, seed)
            for name, (residual, alpha) in VARIANTS.items():
                agents[name, seed] = C.train(trans, residual, alpha, args.updates, seed=seed)
                torch.save(agents[name, seed].state_dict(),
                           models / f"cost_no_{holdout}_r{int(residual)}_a{alpha}_s{seed}.pt")
            del trans

        inner = {}      # priors for rule-parameter selection
        for s in src:
            rest = [n for n in src if n != s]
            inner[s] = (np.mean([costs[n] for n in rest], 0),
                        {i: Prior([grids[n] for n in rest], w) for i, w in INTENT_PROFILES.items()})

        for lam in LAMBDAS:
            chosen = {}
            for family, rules in RULES.items():
                scores = []
                for rule in rules:
                    vals = []
                    for s in src:
                        c_in, priors = inner[s]
                        for i, w in INTENT_PROFILES.items():
                            R = grids[s].rewards(w)
                            order = rule_order(priors[i], c_in, lam, R, rule)
                            vals.append(outcome(order, grids[s].quality(w), R, costs[s], secs[s], lam)[0])
                    scores.append(np.mean(vals))
                chosen[family] = rules[int(np.argmax(scores))]

            for intent, w in INTENT_PROFILES.items():
                cell = f"{holdout}/{intent}"
                prior = Prior([grids[n] for n in src], w)
                R, q = grids[holdout].rewards(w), grids[holdout].quality(w)

                def score(order):
                    return outcome(order, q, R, costs[holdout], secs[holdout], lam)

                rows = {f: score(rule_order(prior, mean_cost, lam, R, r)) for f, r in chosen.items()}
                for name in VARIANTS:
                    rows[name] = np.mean(
                        [score(C.search(agents[name, s], prior, mean_cost, lam, w, R))
                         for s in args.seeds], 0).tolist()
                # upper bound: stop at the best moment of any rule order, knowing the truth
                rows["hindsight stop"] = max(
                    (score(full[:k]) for o in ORDERS
                     for full in [rule_order(prior, mean_cost, lam, R, ("fixed", o, C.HORIZON))]
                     for k in range(1, len(full) + 1)), key=lambda x: x[0])
                for m, row in rows.items():
                    res.setdefault(str(lam), {}).setdefault(m, {})[cell] = row
        print(f"{holdout:14s} done ({time.time() - t0:.0f}s)", flush=True)

    out = Path(args.out)
    (out / "cost_results.json").write_text(
        json.dumps({"args": vars(args), "results": res}, indent=1), encoding="utf-8")
    report = render(res)
    (out / "COST_REPORT.md").write_text(report, encoding="utf-8")
    print(report)


def render(res: dict) -> str:
    L = ["# 시간 비용을 고려한 탐색 (RL v4) — LODO", "",
         "- 효용 = 품질 − λ × 비용 (비용 1 = 그 데이터셋의 중앙값 설정), 36셀 평균",
         f"- 주 모델: {PRIMARY} · 상대: gain stop · 성공 기준: λ={TARGET_LAMBDAS}에서 +0.01 이상, "
         "9개 데이터셋 대부분 개선", ""]
    verdict = []
    for lam, methods in res.items():
        L += [f"## λ = {lam}", "", "| 방법 | 효용 | 품질 | 평가 수 | 초 |", "|---|---|---|---|---|"]
        for m, cells in methods.items():
            u, q, n, s = np.mean(list(cells.values()), 0)
            L.append(f"| {m} | {u:.3f} | {q:.3f} | {n:.1f} | {s:.1f} |")
        L += ["", "| RL 변형 − gain stop | Δ 효용 | 나아진 데이터셋 | 나빠진 데이터셋 |", "|---|---|---|---|"]
        for m in VARIANTS:
            d = {c: methods[m][c][0] - methods["gain stop"][c][0] for c in methods[m]}
            per = [np.mean([v for c, v in d.items() if c.startswith(n + "/")]) for n in ALL_DATASETS]
            better, worse = sum(x > 1e-9 for x in per), sum(x < -1e-9 for x in per)
            delta = float(np.mean(list(d.values())))
            L.append(f"| {m} | {delta:+.4f} | {better}/9 | {worse}/9 |")
            if m == PRIMARY and float(lam) in TARGET_LAMBDAS:
                verdict.append(delta >= 0.01 and better >= 6)
        L.append("")
    L += [f"**판정 (주 모델): {'성공' if verdict and all(verdict) else '실패'}**"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
