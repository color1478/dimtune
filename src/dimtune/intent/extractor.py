"""Natural-language intent -> metric weight vector w.

Design (docs/DESIGN.md §6): the LLM only produces *weights over predefined
metrics* — never a free-form reward — so its output is verifiable, and any
parsing failure falls back to uniform weights (or slider UI on the web side).
"""
from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod

from ..metrics.quality import METRIC_NAMES

METRIC_DESCRIPTIONS = {
    "trustworthiness": "가까워 보이는 점들이 실제로도 가까움 (거짓 이웃 억제, 국소 신뢰도)",
    "continuity": "실제로 가까운 점들이 투영에서도 가까움 (이웃 손실 억제)",
    "knn_accuracy": "같은 클래스/군집이 임베딩에서 잘 뭉침 (군집·클래스 구조)",
    "distance_correlation": "멀고 가까움의 전체적 비율 보존 (전역 구조)",
}


def normalize_weights(raw: dict) -> dict[str, float]:
    """Clamp to [0, inf), keep known metrics, renormalize to sum 1."""
    w = {name: max(0.0, float(raw.get(name, 0.0))) for name in METRIC_NAMES}
    total = sum(w.values())
    if total <= 0:
        return {name: 1.0 / len(METRIC_NAMES) for name in METRIC_NAMES}
    return {name: v / total for name, v in w.items()}


class IntentExtractor(ABC):
    @abstractmethod
    def extract(self, text: str) -> dict[str, float]:
        """Return normalized metric weights for a natural-language intent."""


class RuleBasedExtractor(IntentExtractor):
    """Keyword fallback — also the offline/dev default (no API key needed)."""

    RULES = [
        (r"군집|클러스터|cluster|분리|나뉘|그룹", {"knn_accuracy": 2.0, "trustworthiness": 1.0}),
        (r"전체|전역|global|거리|비율|관계", {"distance_correlation": 2.0, "continuity": 1.0}),
        (r"국소|local|이웃|가까운|디테일|세부", {"trustworthiness": 2.0, "continuity": 2.0}),
        (r"왜곡|정확|신뢰|믿을", {"trustworthiness": 2.0}),
    ]

    def extract(self, text: str) -> dict[str, float]:
        raw = {name: 0.5 for name in METRIC_NAMES}  # smoothing prior
        for pattern, boosts in self.RULES:
            if re.search(pattern, text, flags=re.IGNORECASE):
                for name, b in boosts.items():
                    raw[name] += b
        return normalize_weights(raw)


class LLMExtractor(IntentExtractor):
    """Claude API-backed extractor with JSON-schema-constrained output."""

    PROMPT = """당신은 차원 축소 시각화 품질 지표의 가중치를 정하는 도우미입니다.
사용자의 분석 의도를 읽고, 아래 지표에 대한 가중치(합=1)를 JSON으로만 출력하세요.

지표 설명:
{descriptions}

예시:
- "군집이 잘 보이게 해줘" -> {{"trustworthiness": 0.3, "continuity": 0.1, "knn_accuracy": 0.5, "distance_correlation": 0.1}}
- "전체적인 데이터 모양을 보고 싶어" -> {{"trustworthiness": 0.15, "continuity": 0.2, "knn_accuracy": 0.05, "distance_correlation": 0.6}}

사용자 의도: {text}

JSON만 출력:"""

    def __init__(self, model: str = "claude-sonnet-4-5", fallback: IntentExtractor | None = None):
        self.model = model
        self.fallback = fallback or RuleBasedExtractor()

    def extract(self, text: str) -> dict[str, float]:
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
            descriptions = "\n".join(f"- {k}: {v}" for k, v in METRIC_DESCRIPTIONS.items())
            msg = client.messages.create(
                model=self.model,
                max_tokens=300,
                messages=[{
                    "role": "user",
                    "content": self.PROMPT.format(descriptions=descriptions, text=text),
                }],
            )
            body = msg.content[0].text
            match = re.search(r"\{.*\}", body, flags=re.DOTALL)
            if not match:
                raise ValueError("no JSON in LLM output")
            return normalize_weights(json.loads(match.group()))
        except Exception:
            return self.fallback.extract(text)
