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
    "trustworthiness": "points that look close really are close (suppress false neighbours, local trust)",
    "continuity": "points close in the original stay close in the projection (suppress lost neighbours)",
    "knn_accuracy": "the same class/cluster groups tightly in the embedding (cluster and class structure)",
    "distance_correlation": "the overall ratio of far and near is preserved (global structure)",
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
        (r"군집|클러스터|분리|나뉘|그룹|cluster|group|separat|class",
         {"knn_accuracy": 2.0, "trustworthiness": 1.0}),
        (r"전체|전역|거리|비율|관계|global|overall|distance|spread|layout",
         {"distance_correlation": 2.0, "continuity": 1.0}),
        (r"국소|이웃|가까운|디테일|세부|local|neighbou?r|detail|fine|close",
         {"trustworthiness": 2.0, "continuity": 2.0}),
        (r"왜곡|정확|신뢰|믿을|distort|accurate|trust|reliab|faithful",
         {"trustworthiness": 2.0}),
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

    PROMPT = """You set the weights of dimensionality-reduction quality metrics.
Read the user's analysis intent and output ONLY a JSON object of weights summing to 1.

Metrics:
{descriptions}

Examples:
- "make the clusters stand out" -> {{"trustworthiness": 0.3, "continuity": 0.1, "knn_accuracy": 0.5, "distance_correlation": 0.1}}
- "I want the overall shape of the data" -> {{"trustworthiness": 0.15, "continuity": 0.2, "knn_accuracy": 0.05, "distance_correlation": 0.6}}
"""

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
