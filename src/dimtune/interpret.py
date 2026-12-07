"""Analysis result -> plain-language interpretation (studio '결과 해석' panel).

The client sends only values the system already computed (weights, metrics,
cluster explanation, reliability). An LLM may rewrite them into prose, but it
must never introduce numbers of its own — so the same facts also drive a
template fallback, which is what runs until an LLM is connected.
"""
from __future__ import annotations

import json

PROMPT = """당신은 차원 축소 결과를 비전문가에게 설명하는 도우미입니다.
아래 근거 값만 사용해 3~5문장으로 설명하세요. 근거에 없는 수치나 사실은 쓰지 마세요.
1) 사용자의 의도에서 무엇을 가장 크게 봤고 지금 그림이 어떤 설정인지
2) 그림에 보이는 덩어리와 각 덩어리를 만드는 변수
3) 이 그림에서 믿기 어려운 부분

근거 값(JSON):
{facts}"""


def _pct(v) -> str:
    return f"{100 * float(v):.0f}%"


def build_prompt(facts: dict) -> str:
    return PROMPT.format(facts=json.dumps(facts, ensure_ascii=False, indent=1))


def template_lines(facts: dict) -> list[str]:
    cfg = facts.get("config", {})
    q = facts.get("quality", {})
    lines = []

    intent, top = facts.get("intent"), facts.get("top_metric")
    head = (f"‘{intent}’ 요청에서 가장 크게 반영한 기준: {top['phrase']} ({_pct(top['weight'])})."
            if intent and top else "의도 입력이 없어 지표 4개를 같은 비중으로 봤습니다.")
    where = (f" 지금 그림은 {cfg.get('method', '').upper()} {cfg.get('params_text', '')} 설정,"
             f" 후보 {cfg.get('n_candidates')}개 중 점수 {cfg.get('rank')}위입니다.")
    if cfg.get("by_policy"):
        where += " 강화학습 정책이 추천한 설정입니다."
    lines.append(head + where)

    clusters = facts.get("clusters", [])
    if clusters:
        parts = []
        for c in clusters[:3]:
            lab = f", 주 라벨 {c['dominant_label']} {_pct(c['purity'])}" if c.get("purity") is not None else ""
            feats = ", ".join(f"{f['name']} {'높음' if f['effect'] >= 0 else '낮음'}"
                              for f in c.get("top_features", [])[:2])
            parts.append(f"C{c['id']}(전체의 {_pct(c['share'])}{lab})는 {feats}")
        lines.append(f"그림 위 덩어리 {q.get('k', len(clusters))}개 — " + " / ".join(parts) + ".")

    lost = q.get("low_reliability_share")
    if lost is not None:
        s = f"원래 이웃을 절반 넘게 잃은 점 {_pct(lost)}: "
        s += ("덩어리 사이 거리는 해석에 주의가 필요합니다." if lost > 0.25
              else "점들의 이웃 관계는 대체로 유지됐습니다.")
        if clusters:
            w = min(clusters, key=lambda c: c["reliability"])
            s += f" 이웃 보존율이 가장 낮은 덩어리는 C{w['id']} ({_pct(w['reliability'])})."
        lines.append(s)

    lines.append("덩어리는 이 그림 위에서 나눈 것이라 설정을 바꾸면 달라질 수 있습니다.")
    return lines


class TemplateInterpreter:
    """Default until an LLM is connected: same facts, fixed sentences."""

    def interpret(self, facts: dict) -> dict:
        return {"source": "template", "lines": template_lines(facts), "prompt": build_prompt(facts)}
