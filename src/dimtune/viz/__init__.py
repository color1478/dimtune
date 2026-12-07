"""Result visualization: model comparison, data analysis, cluster explanation."""
from .explain import (
    core_score,
    describe_dataset,
    explain_clusters,
    feature_profile,
    feature_relations,
    find_clusters,
    neighborhood_preservation,
)
from .pipeline import (
    build_payload,
    curves_from_transfer,
    evaluate_config,
    explain_config,
    label_palette,
    select_candidates,
    subsample,
    thumb_colors,
)
from .report import ASSETS, build_report, render_tokens, write_report

__all__ = [
    "ASSETS",
    "build_payload",
    "build_report",
    "core_score",
    "curves_from_transfer",
    "describe_dataset",
    "evaluate_config",
    "explain_clusters",
    "explain_config",
    "find_clusters",
    "label_palette",
    "neighborhood_preservation",
    "render_tokens",
    "select_candidates",
    "subsample",
    "thumb_colors",
    "write_report",
]
