"""Budget sweep: where (if anywhere) does the RL policy actually have an edge?

`evaluate_lodo.py` compares searchers at budget 20 — but the grid holds only 46
configs, so 20 random evaluations already cover 43% of the whole space. That is
not a sample-efficiency regime; it is nearly exhaustive search. The product,
meanwhile, shows its recommendation after *one* policy rollout of a few steps.

This script re-reads the stored best-so-far curves (no re-running) and reports
normalized quality after k = 1, 2, 3, 5, 10, 20 evaluations, overall and split
by intent profile — the regime where "few steps to a good config" is a claim
that can be true or false.

Usage:
    python scripts/analyze_budget.py [--in experiments/lodo_results.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):  # Windows cp949 console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEARCHERS = ["rl", "hybrid", "bo", "random"]
LABELS = {"rl": "RL", "hybrid": "HYB", "bo": "BO", "random": "RND"}
KS = [1, 2, 3, 5, 10, 20]


def norm_at_k(curve: list[float], lo: float, hi: float, k: int) -> float:
    """Normalized best-so-far after k evaluations (curves are already cumulative)."""
    span = max(hi - lo, 1e-12)
    v = curve[min(k, len(curve)) - 1]
    return (min(v, hi) - lo) / span


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="experiments/lodo_results.json")
    ap.add_argument("--out", default="experiments/BUDGET_SWEEP.md")
    args = ap.parse_args()

    data = json.loads(Path(args.inp).read_text(encoding="utf-8"))
    intents = list(data["protocol"]["intents"])

    # by[searcher][k] = list of normalized values; by_intent[intent][searcher][k]
    by = {s: {k: [] for k in KS} for s in SEARCHERS}
    by_intent = {i: {s: {k: [] for k in KS} for s in SEARCHERS} for i in intents}
    # per-(holdout,intent) winner at k=3, for the "where does RL help" table
    wins = {s: 0 for s in SEARCHERS}
    rl_edge = []  # (holdout, intent, rl@3, best_other@3)

    for holdout, per_intent in data["holdouts"].items():
        for intent, res in per_intent.items():
            lo = res["grid_min"]
            hi = res["grid_optimum"]["reward"]
            cell = {}
            for s in SEARCHERS:
                if s not in res["runs"]:
                    continue
                for k in KS:
                    vals = [norm_at_k(r["curve"], lo, hi, k) for r in res["runs"][s]]
                    by[s][k].extend(vals)
                    by_intent[intent][s][k].extend(vals)
                cell[s] = float(np.mean(
                    [norm_at_k(r["curve"], lo, hi, 3) for r in res["runs"][s]]))
            best = max(cell, key=cell.get)
            wins[best] += 1
            other = max(v for s, v in cell.items() if s != "rl")
            rl_edge.append((holdout, intent, cell["rl"], other, cell["rl"] - other))

    lines = ["# 예산 구간별 정규화 품질 (budget sweep)\n"]
    lines.append("저장된 best-so-far 곡선을 재분석한 것입니다 (재실행 없음). 값은 "
                 "홀드아웃 그리드 min–max 정규화 기준 **k회 평가 후 최고 품질**의 "
                 "전체 평균(9 홀드아웃 × 의도 4종 × 시드)입니다.\n")
    lines.append("> 예산 20회는 46설정 그리드의 43%를 훑는 것이므로 거의 전수 탐색입니다. "
                 "sample efficiency 주장이 의미를 갖는 구간은 k ≤ 5입니다.\n")

    lines.append("## 전체 평균\n")
    lines.append("| searcher | " + " | ".join(f"k={k}" for k in KS) + " |")
    lines.append("|---" * (len(KS) + 1) + "|")
    for s in SEARCHERS:
        if not by[s][1]:
            continue
        lines.append(f"| {LABELS[s]} | " +
                     " | ".join(f"{np.mean(by[s][k]):.3f}" for k in KS) + " |")

    lines.append("\n## 의도 프로파일별\n")
    for intent in intents:
        lines.append(f"**{intent}**\n")
        lines.append("| searcher | " + " | ".join(f"k={k}" for k in KS) + " |")
        lines.append("|---" * (len(KS) + 1) + "|")
        for s in SEARCHERS:
            if not by_intent[intent][s][1]:
                continue
            lines.append(f"| {LABELS[s]} | " +
                         " | ".join(f"{np.mean(by_intent[intent][s][k]):.3f}"
                                   for k in KS) + " |")
        lines.append("")

    lines.append("## k=3에서 RL이 이기는 / 지는 조건\n")
    lines.append(f"- (홀드아웃, 의도) 36개 셀 중 k=3 평균 최고: " +
                 ", ".join(f"{LABELS[s]} {wins[s]}" for s in SEARCHERS))
    lines.append("\n| holdout | intent | RL@3 | 최고 타 탐색기@3 | 차이 |")
    lines.append("|---|---|---|---|---|")
    for h, i, rl, other, delta in sorted(rl_edge, key=lambda t: -t[4]):
        lines.append(f"| {h} | {i} | {rl:.3f} | {other:.3f} | {delta:+.3f} |")

    out = Path(args.out)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}\n")
    print("\n".join(lines[4:14]))


if __name__ == "__main__":
    main()
