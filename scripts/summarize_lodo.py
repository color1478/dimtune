"""Aggregate experiments/lodo_results.json into a readable report.

Produces experiments/LODO_REPORT.md with:
  * per-(holdout, intent) sample-efficiency table — mean steps-to-95%,
    normalized AUC, final normalized quality for RL / BO / random,
  * G2 check: RL pick vs manual-default baselines (best-of-defaults, PCA),
  * aggregate means over all holdouts (the headline numbers).

Usage:
    python scripts/summarize_lodo.py [--in experiments/lodo_results.json]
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


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _mean_steps(xs, budget):
    """Mean steps-to-threshold; runs that never reach it count as budget+1
    (dropping them would reward searchers that fail often)."""
    return float(np.mean([budget + 1 if x is None else x for x in xs]))


def _fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="experiments/lodo_results.json")
    ap.add_argument("--out", default="experiments/LODO_REPORT.md")
    args = ap.parse_args()

    data = json.loads(Path(args.inp).read_text(encoding="utf-8"))
    proto = data["protocol"]
    budget = proto["budget"]

    lines = []
    lines.append("# LODO 전이 평가 리포트\n")
    lines.append(f"- 데이터셋 {len(data['holdouts'])}종 leave-one-dataset-out, "
                 f"평가 예산 {budget}회, 의도 프로파일 {len(proto['intents'])}종")
    lines.append(f"- RL: 학습 시드 {proto['train_seeds']} (홀드아웃 제외 8종으로 재학습), "
                 f"BO(TPE)·랜덤: 시드 {proto['search_seeds']}")
    lines.append("- 정규화: 홀드아웃 그리드(46설정)의 해당 의도 보상 min–max 기준. "
                 "`steps95` = 정규화 0.95 도달까지의 평가 횟수(작을수록 좋음), "
                 "`AUC` = best-so-far 곡선의 정규화 평균(클수록 좋음)\n")

    # ------------------------------------------------------------------
    # per-(holdout, intent) table
    agg = {s: {"steps95": [], "auc": [], "final": []} for s in SEARCHERS}
    g2 = {"vs_best_default": [], "vs_pca": []}
    reach95 = {s: [0, 0] for s in SEARCHERS}  # [reached, total runs]

    lines.append("## 홀드아웃 × 의도별 결과\n")
    hdr = "| holdout | intent "
    hdr += "".join(f"| {LABELS[s]} steps95 " for s in SEARCHERS)
    hdr += "".join(f"| {LABELS[s]} AUC " for s in SEARCHERS)
    hdr += "| RL final | 그리드 최적 | manual best | PCA |"
    lines.append(hdr)
    lines.append("|---" * (2 + 2 * len(SEARCHERS) + 4) + "|")

    for holdout, intents in data["holdouts"].items():
        for intent, res in intents.items():
            runs = res["runs"]
            searchers = [s for s in SEARCHERS if s in runs]
            row_stats = {}
            for s in searchers:
                row_stats[s] = {
                    "steps95": _mean_steps([r["steps_to_95"] for r in runs[s]], budget),
                    "auc": _mean([r["auc_norm"] for r in runs[s]]),
                    "final": _mean([r["final_norm"] for r in runs[s]]),
                    "best": max(r["best_reward"] for r in runs[s]),
                }
                for r in runs[s]:
                    reach95[s][1] += 1
                    if r["steps_to_95"] is not None:
                        reach95[s][0] += 1
                agg[s]["steps95"].append(row_stats[s]["steps95"])
                agg[s]["auc"].append(row_stats[s]["auc"])
                agg[s]["final"].append(row_stats[s]["final"])

            manual = res["manual"]
            rl_best = row_stats["rl"]["best"]
            g2["vs_best_default"].append(
                100.0 * (rl_best - manual["best_default"]) / manual["best_default"])
            g2["vs_pca"].append(
                100.0 * (rl_best - manual["pca_default"]) / manual["pca_default"])

            row = f"| {holdout} | {intent} "
            row += "".join(f"| {_fmt(row_stats[s]['steps95'], 1)} "
                           for s in searchers)
            row += "".join(f"| {_fmt(row_stats[s]['auc'], 3)} "
                           for s in searchers)
            row += (f"| {_fmt(row_stats['rl']['final'], 3)} "
                    f"| {res['grid_optimum']['reward']:.4f} "
                    f"| {manual['best_default']:.4f} "
                    f"| {manual['pca_default']:.4f} |")
            lines.append(row)

    # ------------------------------------------------------------------
    lines.append("\n## 전체 집계 (모든 홀드아웃 × 의도 평균)\n")
    lines.append("| searcher | steps95 (평균) | 95% 도달률 | AUC | final (정규화) |")
    lines.append("|---|---|---|---|---|")
    for s in SEARCHERS:
        if not agg[s]["auc"]:
            continue
        rr = reach95[s]
        lines.append(
            f"| {s} | {_fmt(_mean(agg[s]['steps95']), 2)} "
            f"| {100.0 * rr[0] / max(rr[1], 1):.0f}% ({rr[0]}/{rr[1]}) "
            f"| {_fmt(_mean(agg[s]['auc']), 3)} "
            f"| {_fmt(_mean(agg[s]['final']), 3)} |")

    lines.append("\n## G2: 수동 튜닝 대비 품질 (RL 선택 설정 기준, % 상대 향상)\n")
    lines.append(f"- vs **best-of-defaults** (3기법 기본값 중 최선): "
                 f"평균 {np.mean(g2['vs_best_default']):+.2f}% "
                 f"(중앙값 {np.median(g2['vs_best_default']):+.2f}%, "
                 f"최솟값 {np.min(g2['vs_best_default']):+.2f}%)")
    lines.append(f"- vs **PCA 기본값** (비전문가의 흔한 선택): "
                 f"평균 {np.mean(g2['vs_pca']):+.2f}% "
                 f"(중앙값 {np.median(g2['vs_pca']):+.2f}%, "
                 f"최솟값 {np.min(g2['vs_pca']):+.2f}%)")

    out = Path(args.out)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
