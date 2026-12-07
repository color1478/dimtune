"""Analysis result -> plain-language interpretation (the studio's summary panel).

The client sends only values the system already computed (weights, metrics,
cluster explanation, reliability). An LLM may rewrite them into prose, but it
must never introduce numbers of its own — so the same facts also drive a
template fallback, which is what runs until an LLM is connected.
"""
from __future__ import annotations

import json

PROMPT = """You explain a dimensionality-reduction result to a non-expert.
Use ONLY the facts below and write 3-5 sentences. Never introduce a number or
a claim that is not in the facts.
1) What the user's intent weighted most, and which config is on screen
2) The clusters in the picture and the variables that make each one
3) What in this picture should not be trusted

Facts (JSON):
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
    head = (f"‘{intent}’ weighted {top['phrase']} most ({_pct(top['weight'])})."
            if intent and top else "No intent given, so all four metrics were weighted equally.")
    where = (f" This picture is {cfg.get('method', '').upper()} {cfg.get('params_text', '')},"
             f" ranked {cfg.get('rank')} of {cfg.get('n_candidates')} candidates by score.")
    if cfg.get("by_policy"):
        where += " It is the config the RL policy recommended."
    lines.append(head + where)

    clusters = facts.get("clusters", [])
    if clusters:
        parts = []
        for c in clusters[:3]:
            lab = (f", mostly label {c['dominant_label']} at {_pct(c['purity'])}"
                   if c.get("purity") is not None else "")
            feats = ", ".join(f"{f['name']} {'high' if f['effect'] >= 0 else 'low'}"
                              for f in c.get("top_features", [])[:2])
            parts.append(f"C{c['id']} ({_pct(c['share'])} of all{lab}) has {feats}")
        lines.append(f"{q.get('k', len(clusters))} clusters on screen — " + " / ".join(parts) + ".")

    lost = q.get("low_reliability_share")
    if lost is not None:
        s2 = f"{_pct(lost)} of points lost more than half their original neighbours: "
        s2 += ("caution — do not read distances between clusters." if lost > 0.25
               else "neighbourhoods are mostly preserved.")
        if clusters:
            w = min(clusters, key=lambda c: c["reliability"])
            s2 += f" Least reliable cluster: C{w['id']} ({_pct(w['reliability'])})."
        lines.append(s2)

    lines.append("Clusters are cut from this picture, so a different config can change them.")
    return lines


class TemplateInterpreter:
    """Default until an LLM is connected: same facts, fixed sentences."""

    def interpret(self, facts: dict) -> dict:
        return {"source": "template", "lines": template_lines(facts), "prompt": build_prompt(facts)}
