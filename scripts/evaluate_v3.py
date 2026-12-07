"""LODO comparison: portfolio vs RL v3 (pick-a-config) vs RL v2 vs random / BO.

Same protocol as evaluate_intent.py: 9 holdouts x 4 intents, the system sees
ŵ (oracle = w*, or extracted from a sentence), picks the best visited config by
ŵ, and that config is scored by w* (0 = grid worst, 1 = grid best).
BO is run with w* only.

    python scripts/evaluate_v3.py
    python scripts/evaluate_v3.py --drop-siblings   # no digits<->optdigits transfer

Outputs: experiments/v3_results[_nosib].json, experiments/V3_REPORT[_nosib].md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from dimtune.baselines import bo_search
from dimtune.cache import EmbeddingCache
from dimtune.data import load_dataset
from dimtune.eval import GridView
from dimtune.intent import RuleBasedExtractor
from dimtune.rl import pick
from dimtune.rl.agent import DiscreteCQLAgent
from dimtune.rl.portfolio import Prior, portfolio_search
from dimtune.rl.rollout import rl_rollout

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_intent import SENTENCES  # noqa: E402
from evaluate_lodo import ALL_DATASETS, INTENT_PROFILES  # noqa: E402

SIBLINGS = {"digits": "optdigits", "optdigits": "digits"}
KS = [1, 3, 4, 5, 10, 20]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.1, 1.0])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--drop-siblings", action="store_true")
    args = ap.parse_args()
    suffix = "_nosib" if args.drop_siblings else ""
    models = Path("models") / f"lodo_v3{suffix}"
    models.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    cache = EmbeddingCache("cache_store")
    data = {n: load_dataset(n) for n in ALL_DATASETS}
    grids = {n: GridView(data[n], cache) for n in ALL_DATASETS}
    rule = RuleBasedExtractor()
    extracted = {i: [rule.extract(s) for s in sents] for i, sents in SENTENCES.items()}

    # res[mode][method][cell] = {k: quality}
    res: dict = {"oracle": {}, "rule": {}}
    t0 = time.time()
    for holdout in ALL_DATASETS:
        drop = {holdout} | ({SIBLINGS.get(holdout)} if args.drop_siblings else set())
        src = {n: g for n, g in grids.items() if n not in drop}
        agents: dict = {}
        for seed in args.seeds:
            trans = pick.collect(src, episodes=args.episodes, random_state=seed)
            for a in args.alphas:
                agents[a, seed] = pick.train(trans, updates=args.updates, alpha=a, seed=seed)
                torch.save(agents[a, seed].state_dict(),
                           models / f"pick_no_{holdout}_a{a}_s{seed}.pt")
        old = [] if args.drop_siblings else [
            DiscreteCQLAgent.from_checkpoint(f"models/lodo_v2_c001/cql_no_{holdout}_s{s}.pt")
            for s in args.seeds]
        grid = grids[holdout]
        priors: dict = {}

        def orders(w: dict) -> dict[str, list]:
            """method -> list of runs; a run maps budget k -> visited configs."""
            key = tuple(sorted(w.items()))
            if key in priors:
                return priors[key]
            prior, R, K = Prior(list(src.values()), w), grid.rewards(w), max(KS)

            def prefix(order):
                return {k: order[:k] for k in KS}

            out = {
                "portfolio": [prefix(portfolio_search(prior, R, K))],
                "adaptive": [prefix(portfolio_search(prior, R, K, adaptive=True))],
                "random": [prefix(np.random.default_rng(s).permutation(len(R))[:K].tolist())
                           for s in range(5)],
            }
            for a in args.alphas:
                out[f"rl3 a={a}"] = [prefix(pick.search(agents[a, s], prior, w, R, K))
                                     for s in args.seeds]
                out[f"rl3 a={a} +warm{args.warm}"] = [
                    prefix(pick.search(agents[a, s], prior, w, R, K, warm=args.warm))
                    for s in args.seeds]
            if old:
                out["rl2"] = [
                    {k: [grid.idx(m, p) for m, p, _ in
                         rl_rollout(ag, data[holdout], w, cache, k, start="pca")["visited"]]
                     for k in KS} for ag in old]
            priors[key] = out
            return out

        for intent, w_true in INTENT_PROFILES.items():
            q, cell = grid.quality(w_true), f"{holdout}/{intent}"
            for mode, w_hats in (("oracle", [w_true]), ("rule", extracted[intent])):
                acc: dict = {}
                for w in w_hats:
                    R = grid.rewards(w)
                    for method, runs in orders(w).items():
                        for run in runs:
                            acc.setdefault(method, []).append(
                                [q[max(run[k], key=lambda i: R[i])] for k in KS])
                for method, rows in acc.items():
                    res[mode].setdefault(method, {})[cell] = dict(
                        zip(map(str, KS), np.mean(rows, 0).tolist()))
            bo_rows = []
            for s in range(5):
                hist = bo_search(data[holdout], w_true, cache, budget=max(KS), random_state=s)["history"]
                visited = [grid.idx(h["method"], h["params"]) for h in hist]
                bo_rows.append([max(q[i] for i in visited[:k]) for k in KS])
            res["oracle"].setdefault("bo", {})[cell] = dict(
                zip(map(str, KS), np.mean(bo_rows, 0).tolist()))
        print(f"{holdout:14s} done ({time.time() - t0:.0f}s)", flush=True)

    Path(f"experiments/v3_results{suffix}.json").write_text(
        json.dumps({"args": vars(args), "results": res}, indent=1), encoding="utf-8")
    report = render(res, args)
    Path(f"experiments/V3_REPORT{suffix.upper() if suffix else ''}.md").write_text(
        report, encoding="utf-8")
    print(report)


def render(res: dict, args) -> str:
    L = ["# 포트폴리오 vs RL v3 (설정 직접 선택) — LODO", "",
         f"- 9 holdout × 4 의도, 학습 시드 {args.seeds}, 업데이트 {args.updates}, "
         f"형제 데이터셋 제외: {args.drop_siblings}",
         "- 값: 그리드 정규화 품질 (0 = 최악, 1 = 최적), 36셀 평균. k = 평가 횟수", ""]
    for mode, title in (("oracle", "진짜 의도를 알 때"), ("rule", "문장에서 규칙 추출")):
        L += [f"## {title}", "", "| 방법 | " + " | ".join(f"k={k}" for k in KS) + " |",
              "|" + "---|" * (len(KS) + 1)]
        for m, cells in res[mode].items():
            L.append(f"| {m} | " + " | ".join(
                f"{np.mean([c[str(k)] for c in cells.values()]):.3f}" for k in KS) + " |")
        L.append("")
    L += ["## 포트폴리오 대비 쌍대 비교 (진짜 의도, 셀별 Wilcoxon)", "",
          "| 방법 | k | Δ | 승/동/패 | p |", "|---|---|---|---|---|"]
    base = res["oracle"]["portfolio"]
    for m, cells in res["oracle"].items():
        if m == "portfolio":
            continue
        for k in ("3", "5", "10"):
            d = np.array([cells[c][k] - base[c][k] for c in base])
            w, l = int((d > 1e-9).sum()), int((d < -1e-9).sum())
            p = wilcoxon(d).pvalue if w + l else 1.0
            L.append(f"| {m} | {k} | {d.mean():+.3f} | {w}/{len(d) - w - l}/{l} | {p:.2g} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
