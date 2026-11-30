"""Hidden-intent evaluation — the reproducible source of DimTune.pptx §2-3, §11, §13.

Protocol (deck §7, 그림 2): the true intent w* is hidden from the system. It
only receives a sentence that expresses w*, extracts weights ŵ from it, lets
the LODO policy (never trained on this dataset) search with ŵ, picks the best
config *by ŵ*, and that config is then scored with w*. Every score is
grid-normalized: 0 = worst config of the dataset's grid under w*, 1 = best.

Rows of the main table (deck §11), all at the same evaluation budget k:
    PCA default           the non-expert default (1 evaluation)
    manual (3 / 4)        each method at its default params, best kept — w*
                          chooses (generous analyst). 3 = PCA/UMAP/t-SNE as in
                          the deck (v1 grid), 4 = + PaCMAP (v2 grid)
    RL, intent unknown    ŵ = uniform
    RL + extractor        ŵ = extractor(sentence)  (rule; llm with --extractor llm)
    RL, oracle intent     ŵ = w*  (upper bound of the policy)
    random + extractor    k distinct random configs, best by ŵ (reference)
    grid optimum          1.0 by definition

Loss decomposition (deck §13), per cell:
    total       = 1 - q(RL + extractor)
    policy      = 1 - q(RL oracle)
    translation = q(RL oracle) - q(RL + extractor)      (total = policy + translation)

Grid-only statistics (deck §2-3) need no policy: PCA-default loss, the
cross-loss matrix between intents, number of distinct optima per dataset.

Usage:
    python scripts/evaluate_intent.py                        # rule extractor, k=3,4
    python scripts/evaluate_intent.py --ks 3 4 5 --extractor rule llm
    python scripts/evaluate_intent.py --models models/lodo_v2_c002

Outputs: experiments/intent_eval_v2.json, experiments/INTENT_EVAL_v2.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from dimtune.cache import EmbeddingCache
from dimtune.data import load_dataset
from dimtune.dr.methods import SEARCH_SPACES, neighbor_configs
from dimtune.eval import GridView, cross_loss, distinct_optima
from dimtune.intent import LLMExtractor, RuleBasedExtractor
from dimtune.metrics.quality import METRIC_NAMES
from dimtune.rl.agent import DiscreteCQLAgent
from dimtune.rl.rollout import rl_rollout

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_lodo import ALL_DATASETS, INTENT_PROFILES  # noqa: E402

UNIFORM = {m: 1.0 / len(METRIC_NAMES) for m in METRIC_NAMES}

# What a non-expert might type for each hidden intent. Deliberately mixed:
# some sentences hit the rule extractor's keywords, some do not — the
# translation error is only meaningful if the sentences are not written to
# please the extractor. Written by the evaluators, so still a biased sample.
SENTENCES: dict[str, list[str]] = {
    "uniform": [
        "데이터를 한번 보고 싶어",
        "적당히 잘 보이게 해줘",
        "이 데이터 시각화해줘",
        "무난하게 보여줘",
        "어떤 데이터인지 감 잡고 싶어",
    ],
    "cluster": [
        "군집이 잘 나뉘어 보이게 해줘",
        "종류별로 잘 구분되게 보여줘",
        "몇 가지 그룹으로 나뉘는지 알고 싶어",
        "클래스끼리 뭉쳐 보였으면 좋겠어",
        "비슷한 것끼리 묶여서 보이게",
    ],
    "local": [
        "가까운 점들의 관계를 정확하게 보고 싶어",
        "이웃 관계가 왜곡되지 않게 해줘",
        "세부 구조를 자세히 보고 싶어",
        "작은 차이도 놓치지 않게 보여줘",
        "튀는 점이 진짜 튀는 건지 믿을 수 있게",
    ],
    "global": [
        "전체적인 거리 관계를 유지해줘",
        "집단 사이가 얼마나 떨어져 있는지 보고 싶어",
        "전체 모양을 그대로 보여줘",
        "데이터가 전반적으로 어떻게 퍼져 있는지 알고 싶어",
        "멀고 가까운 비율이 맞았으면 좋겠어",
    ],
}

# numbers on the deck, printed next to the re-measured ones
DECK = {
    "pca": 0.303, "manual": 0.881, "rl_uniform": 0.924, "rl_ext": 0.926, "rl_oracle": 0.927,
    "loss_total": 0.074, "loss_translation": 0.010, "loss_policy": 0.063,
    "pca_loss_median": 0.997, "pca_loss_mean": 0.697,
    "cross_cluster_from_global": 0.271, "cross_global_from_cluster": 0.142,
    "uniform_worst": 0.085, "distinct_optima_datasets": "8/9",
}


class _Raise:
    """Fallback that refuses — so a failed LLM call is an error, not silently
    a rule-based result reported under the LLM's name."""

    def extract(self, text: str) -> dict[str, float]:
        raise RuntimeError("LLM extraction failed")


def make_extractors(names: list[str]) -> dict:
    out = {}
    for name in names:
        if name == "rule":
            out["rule"] = RuleBasedExtractor()
        elif name == "llm":
            if not os.environ.get("ANTHROPIC_API_KEY"):
                sys.exit("--extractor llm needs ANTHROPIC_API_KEY")
            try:
                import anthropic  # noqa: F401
            except ImportError:
                sys.exit("--extractor llm needs `pip install anthropic`")
            out["llm"] = LLMExtractor(fallback=_Raise())
        else:
            sys.exit(f"unknown extractor {name!r}")
    return out


def wkey(w: dict) -> tuple:
    return tuple(round(float(w[m]), 6) for m in METRIC_NAMES)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    ap.add_argument("--cache", default="cache_store")
    ap.add_argument("--models", default="models/lodo_v2_c001")
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--start", default="pca", help="RL start (pca = product path)")
    ap.add_argument("--extractor", nargs="+", default=["rule"], choices=["rule", "llm"])
    ap.add_argument("--out", default="experiments/intent_eval_v2.json")
    ap.add_argument("--report", default="experiments/INTENT_EVAL_v2.md")
    args = ap.parse_args()

    extractors = make_extractors(args.extractor)
    # sentences -> ŵ once (an LLM call per sentence, not per dataset)
    extracted = {ex: {intent: [extractors[ex].extract(s) for s in sents]
                      for intent, sents in SENTENCES.items()}
                 for ex in extractors}

    cache = EmbeddingCache(args.cache)
    cells: dict[str, dict] = {}
    grid_stats: dict[str, dict] = {}
    t0 = time.time()

    for name in args.datasets:
        ds = load_dataset(name)
        grid = GridView(ds, cache)
        agents = []
        for seed in args.train_seeds:
            p = Path(args.models) / f"cql_no_{name}_s{seed}.pt"
            if not p.exists():
                sys.exit(f"missing LODO checkpoint {p} — run evaluate_lodo.py first")
            agents.append(DiscreteCQLAgent.from_checkpoint(str(p)))

        # --- grid-only statistics ------------------------------------
        cl = cross_loss(grid, {**INTENT_PROFILES})
        grid_stats[name] = {
            "cross_loss": cl,
            "distinct_optima": distinct_optima(grid, INTENT_PROFILES),
            "optima": {i: list(grid.configs[grid.argmax(w)]) for i, w in INTENT_PROFILES.items()},
        }

        # --- policy rollouts, memoized per (ŵ, k, seed) ------------------
        memo: dict[tuple, int] = {}

        def rl_pick(w_hat: dict, k: int, si: int) -> int:
            key = (wkey(w_hat), k, si)
            if key not in memo:
                out = rl_rollout(agents[si], ds, w_hat, cache, budget=k, start=args.start)
                memo[key] = grid.idx(*out["best_config"])
            return memo[key]

        def random_pick(w_hat: dict, k: int, seed: int) -> int:
            # prefix of one permutation per seed: the k=4 set contains the k=3
            # set, so the best-so-far is monotone in k (as for a real searcher)
            among = np.random.default_rng(seed).permutation(len(grid.configs))[:k].tolist()
            return grid.argmax(w_hat, among=among)

        for intent, w_true in INTENT_PROFILES.items():
            q = grid.quality(w_true)
            opt = grid.argmax(w_true)
            d3 = grid.defaults(["pca", "umap", "tsne"])
            d4 = grid.defaults()
            cell = {
                "pca": float(q[grid.idx("pca", {})]),
                "manual3": float(max(q[i] for i in d3)),
                "manual4": float(max(q[i] for i in d4)),
                "k": {},
                "match_rate": {ex: float(np.mean([grid.argmax(w) == opt
                                                  for w in extracted[ex][intent]]))
                               for ex in extractors},
            }
            for ex in extractors:
                cell[f"manual4_{ex}"] = float(np.mean(
                    [q[grid.argmax(w, among=d4)] for w in extracted[ex][intent]]))
            for k in args.ks:
                row = {}
                seeds = range(len(agents))
                row["rl_uniform"] = float(np.mean([q[rl_pick(UNIFORM, k, s)] for s in seeds]))
                row["rl_oracle"] = float(np.mean([q[rl_pick(w_true, k, s)] for s in seeds]))
                row["random_oracle"] = float(np.mean(
                    [q[random_pick(w_true, k, s)] for s in args.random_seeds]))
                for ex in extractors:
                    ws = extracted[ex][intent]
                    row[f"rl_{ex}"] = float(np.mean(
                        [q[rl_pick(w, k, s)] for w in ws for s in seeds]))
                    row[f"random_{ex}"] = float(np.mean(
                        [q[random_pick(w, k, s)] for w in ws for s in args.random_seeds]))
                cell["k"][str(k)] = row
            cells[f"{name}/{intent}"] = cell
        print(f"{name:14s} done ({time.time() - t0:.0f}s)  distinct optima="
              f"{grid_stats[name]['distinct_optima']}", flush=True)

    result = {
        "protocol": {
            "models": args.models, "train_seeds": args.train_seeds,
            "random_seeds": args.random_seeds, "ks": args.ks, "start": args.start,
            "extractors": list(extractors), "datasets": args.datasets,
            "grid_size": sum(1 for m in SEARCH_SPACES for _ in neighbor_configs(m)),
            "intents": INTENT_PROFILES, "sentences": SENTENCES,
            "extracted": {ex: {i: [dict(w) for w in ws] for i, ws in d.items()}
                          for ex, d in extracted.items()},
        },
        "cells": cells,
        "grid_stats": grid_stats,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    Path(args.report).write_text(render_report(result), encoding="utf-8")
    print(f"wrote {out} and {args.report}")


# ----------------------------------------------------------------------
def _stat(a: list[float], b: list[float]) -> str:
    """mean Δ, wins/ties/losses and Wilcoxon p of paired cell values a vs b."""
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    w, t, l = int((d > 1e-9).sum()), int((np.abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())
    try:
        p = wilcoxon(a, b).pvalue if (w + l) > 0 else 1.0
    except ValueError:
        p = float("nan")
    return f"{d.mean():+.3f} | {w}/{t}/{l} | {p:.2g}"


def render_report(res: dict) -> str:
    P, cells, gs = res["protocol"], res["cells"], res["grid_stats"]
    keys = list(cells)
    col = lambda f: [f(cells[c]) for c in keys]  # noqa: E731
    mean = lambda f: float(np.mean(col(f)))  # noqa: E731
    exs = P["extractors"]
    L: list[str] = []
    L.append("# 의도 은닉 평가 (v2 그리드) — DimTune.pptx 수치 재측정\n")
    L.append(f"- 생성: `scripts/evaluate_intent.py` · 원자료: `{Path(P['models']).name}` 정책, "
             f"`intent_eval_v2.json`")
    L.append(f"- 프로토콜: LODO {len(P['datasets'])}개 × 의도 {len(P['intents'])}종 = "
             f"{len(keys)}셀 · 학습 시드 {len(P['train_seeds'])}개 · RL 시작점 `{P['start']}` · "
             f"그리드 {P['grid_size']}설정 정규화(0 = 최악, 1 = 최적, w*로 채점)")
    L.append(f"- 문장: 의도당 {len(next(iter(P['sentences'].values())))}개 (평가자가 작성) · "
             f"추출기: {', '.join(exs)}")
    if "llm" not in exs:
        L.append("- **LLM 추출기는 측정하지 않았습니다** (API 키/패키지 없음). 덱의 "
                 "'RL + LLM' 행은 아래에서 'RL + 규칙 추출'로 대체합니다.")
    L.append("")

    # main table
    L.append("## 1. 정량 결과 (덱 11장)\n")
    head = "| 방법 | 평가 수 | " + " | ".join(f"k={k}" for k in P["ks"]) + " | 덱 |"
    L.append(head)
    L.append("|" + "---|" * (3 + len(P["ks"])))
    L.append(f"| PCA 기본값 | 1 | " + " | ".join(f"{mean(lambda c: c['pca']):.3f}"
                                               for _ in P["ks"]) + f" | {DECK['pca']} |")
    L.append(f"| 수동 튜닝 3기법 (w*로 선택) | 3 | " + " | ".join(
        f"{mean(lambda c: c['manual3']):.3f}" for _ in P["ks"]) + f" | {DECK['manual']} |")
    L.append(f"| 수동 튜닝 4기법 (w*로 선택) | 4 | " + " | ".join(
        f"{mean(lambda c: c['manual4']):.3f}" for _ in P["ks"]) + " | — |")
    for ex in exs:
        L.append(f"| 수동 튜닝 4기법 ({ex} ŵ로 선택) | 4 | " + " | ".join(
            f"{mean(lambda c: c[f'manual4_{ex}']):.3f}" for _ in P["ks"]) + " | — |")
    rows = [("RL, 의도 미지 (균등 ŵ)", "rl_uniform", DECK["rl_uniform"])]
    rows += [(f"RL + {ex} 추출", f"rl_{ex}", DECK["rl_ext"]) for ex in exs]
    rows += [("RL, 오라클 의도 (상한)", "rl_oracle", DECK["rl_oracle"])]
    rows += [(f"무작위 + {ex} 추출 (참고)", f"random_{ex}", "—") for ex in exs]
    rows += [("무작위, 오라클 의도 (참고)", "random_oracle", "—")]
    for label, key, deck in rows:
        vals = " | ".join(f"{mean(lambda c, k=k: c['k'][str(k)][key]):.3f}" for k in P["ks"])
        L.append(f"| {label} | k | {vals} | {deck} |")
    L.append(f"| 그리드 최적 (오라클) | — | " + " | ".join("1.000" for _ in P["ks"]) + " | 1.000 |")
    L.append("")

    # paired comparisons
    ex0 = exs[0]
    L.append("## 2. 쌍대 비교 (셀별, Wilcoxon)\n")
    L.append("| 비교 | Δ 평균 | 승/동/패 | p |")
    L.append("|---|---|---|---|")
    for k in P["ks"]:
        g = lambda key, k=k: col(lambda c: c["k"][str(k)][key])  # noqa: E731
        L.append(f"| k={k} RL+{ex0} vs PCA 기본값 | {_stat(g(f'rl_{ex0}'), col(lambda c: c['pca']))} |")
        L.append(f"| k={k} RL+{ex0} vs 수동 3기법 | {_stat(g(f'rl_{ex0}'), col(lambda c: c['manual3']))} |")
        L.append(f"| k={k} RL+{ex0} vs 수동 4기법 | {_stat(g(f'rl_{ex0}'), col(lambda c: c['manual4']))} |")
        L.append(f"| k={k} RL+{ex0} vs RL 균등 | {_stat(g(f'rl_{ex0}'), g('rl_uniform'))} |")
        L.append(f"| k={k} RL+{ex0} vs 무작위+{ex0} | {_stat(g(f'rl_{ex0}'), g(f'random_{ex0}'))} |")
        L.append(f"| k={k} RL 오라클 vs 무작위 오라클 | {_stat(g('rl_oracle'), g('random_oracle'))} |")
    L.append("")

    # loss decomposition
    L.append("## 3. 손실 분해 (덱 13장)\n")
    L.append("| k | 전체 손실 | 의도 번역 오차 | 정책 오차 | 번역 비중 | 덱 |")
    L.append("|---|---|---|---|---|---|")
    for k in P["ks"]:
        tot = mean(lambda c, k=k: 1 - c["k"][str(k)][f"rl_{ex0}"])
        pol = mean(lambda c, k=k: 1 - c["k"][str(k)]["rl_oracle"])
        tr = tot - pol
        L.append(f"| {k} | {tot:.3f} | {tr:.3f} | {pol:.3f} | {tr / tot if tot else 0:.0%} | "
                 f"{DECK['loss_total']} = {DECK['loss_translation']} + {DECK['loss_policy']} |")
    L.append("")
    L.append(f"추정 가중치로 고른 그리드 최적이 진짜 최적과 일치하는 비율 ({ex0}, 의도별 평균):\n")
    L.append("| 의도 | 일치율 |")
    L.append("|---|---|")
    for intent in P["intents"]:
        v = np.mean([cells[c]["match_rate"][ex0] for c in keys if c.endswith("/" + intent)])
        L.append(f"| {intent} | {v:.0%} |")
    L.append("")

    # grid stats
    L.append("## 4. 그리드 통계 (덱 2·3장, 정책 무관)\n")
    pca_loss = col(lambda c: 1 - c["pca"])
    L.append(f"- PCA 기본값 손실: 중앙값 **{np.median(pca_loss):.3f}** (덱 {DECK['pca_loss_median']}), "
             f"평균 **{np.mean(pca_loss):.3f}** (덱 {DECK['pca_loss_mean']})")
    nd = {d: s["distinct_optima"] for d, s in gs.items()}
    differ = sum(v > 1 for v in nd.values())
    alldiff = [d for d, v in nd.items() if v == len(P["intents"])]
    L.append(f"- 의도별 최적 설정이 갈리는 데이터셋: **{differ}/{len(nd)}** "
             f"(덱 {DECK['distinct_optima_datasets']}) · 4종 모두 다른 데이터셋: "
             f"{', '.join(alldiff) or '없음'}")
    intents = list(P["intents"])
    cl = {t: {s: float(np.mean([gs[d]["cross_loss"][t][s] for d in gs])) for s in intents}
          for t in intents}
    worst_uniform = max(cl[t]["uniform"] for t in intents)
    worst_uniform_cell = max(gs[d]["cross_loss"][t]["uniform"] for d in gs for t in intents)
    L.append(f"- 교차 손실: 군집 목적에 전역 설정 **{cl['cluster']['global']:.3f}** "
             f"(덱 {DECK['cross_cluster_from_global']}), 전역 목적에 군집 설정 "
             f"**{cl['global']['cluster']:.3f}** (덱 {DECK['cross_global_from_cluster']})")
    L.append(f"- 균등 설정 적용 시 최대 손실: 의도별 평균 중 최대 **{worst_uniform:.3f}** "
             f"(덱 {DECK['uniform_worst']}), 셀 단위 최대 {worst_uniform_cell:.3f}")
    L.append("")
    L.append("교차 손실 행렬 (행 = 실제 목적, 열 = 설정을 가져온 목적, 데이터셋 평균):\n")
    L.append("| 실제 \\ 설정 | " + " | ".join(intents) + " |")
    L.append("|" + "---|" * (len(intents) + 1))
    for t in intents:
        L.append(f"| {t} | " + " | ".join(f"{cl[t][s]:.3f}" for s in intents) + " |")
    L.append("")

    # per-cell table
    k0 = str(P["ks"][0])
    L.append(f"## 5. 셀별 (k={k0})\n")
    L.append(f"| 데이터셋/의도 | PCA | 수동3 | 수동4 | RL 균등 | RL+{ex0} | RL 오라클 | 무작위+{ex0} |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in keys:
        r = cells[c]["k"][k0]
        L.append(f"| {c} | {cells[c]['pca']:.3f} | {cells[c]['manual3']:.3f} | "
                 f"{cells[c]['manual4']:.3f} | {r['rl_uniform']:.3f} | {r[f'rl_{ex0}']:.3f} | "
                 f"{r['rl_oracle']:.3f} | {r[f'random_{ex0}']:.3f} |")
    L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
