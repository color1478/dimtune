"""OpenML dataset catalog + loader.

18 curated high-dimensional datasets across domains (의료·제조/센서·이미지·
음성·텍스트·생명정보·합성), all fetched by stable OpenML `data_id` and pushed
through the standard preprocessing pipeline (impute -> standardize ->
stratified subsample, cap 5000).

Downloads are cached by sklearn under ``~/scikit_learn_data`` (override with
the ``SCIKIT_LEARN_DATA`` env var), so each dataset is fetched only once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import MAX_SAMPLES_DEFAULT, Dataset, preprocess

# name -> (openml data_id, domain, rough shape "n x d")
OPENML_CATALOG: dict[str, dict] = {
    # ── 의료 / 화학 / 생명정보 ─────────────────────────────────────────
    "bioresponse":     {"data_id": 4134,  "domain": "medical",   "shape": "3751x1776"},
    "micro-mass":      {"data_id": 1515,  "domain": "medical",   "shape": "571x1300"},
    "arrhythmia":      {"data_id": 5,     "domain": "medical",   "shape": "452x279"},
    "dna":             {"data_id": 40670, "domain": "bio",       "shape": "3186x180"},
    # ── 제조 / 센서 ───────────────────────────────────────────────────
    "har":             {"data_id": 1478,  "domain": "sensor",    "shape": "10299x561"},
    "gas-drift":       {"data_id": 1476,  "domain": "sensor",    "shape": "13910x128"},
    "satimage":        {"data_id": 182,   "domain": "sensor",    "shape": "6430x36"},
    "texture":         {"data_id": 40499, "domain": "sensor",    "shape": "5500x40"},
    # ── 이미지 / 문자 ─────────────────────────────────────────────────
    "mnist":           {"data_id": 554,   "domain": "image",     "shape": "70000x784"},
    "fashion-mnist":   {"data_id": 40996, "domain": "image",     "shape": "70000x784"},
    "usps":            {"data_id": 41082, "domain": "image",     "shape": "9298x256"},
    "optdigits":       {"data_id": 28,    "domain": "image",     "shape": "5620x64"},
    "semeion":         {"data_id": 1501,  "domain": "image",     "shape": "1593x256"},
    "mfeat-factors":   {"data_id": 12,    "domain": "image",     "shape": "2000x216"},
    "mfeat-pixel":     {"data_id": 20,    "domain": "image",     "shape": "2000x240"},
    # ── 음성 / 텍스트 / 기타 ──────────────────────────────────────────
    "isolet":          {"data_id": 300,   "domain": "speech",    "shape": "7797x617"},
    "spambase":        {"data_id": 44,    "domain": "text",      "shape": "4601x57"},
    "madelon":         {"data_id": 1485,  "domain": "synthetic", "shape": "2600x500"},
}


def load_openml(name: str, max_samples: int = MAX_SAMPLES_DEFAULT) -> Dataset:
    """Fetch one catalog dataset from OpenML through the standard pipeline."""
    if name not in OPENML_CATALOG:
        raise KeyError(f"unknown OpenML dataset {name!r}; available: {list(OPENML_CATALOG)}")
    from sklearn.datasets import fetch_openml

    entry = OPENML_CATALOG[name]
    bunch = fetch_openml(data_id=entry["data_id"], as_frame=True, parser="auto")

    df: pd.DataFrame = bunch.data
    # numeric features only; encode any categorical column ordinally
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.factorize(df[col])[0]
    X = df.to_numpy(dtype=np.float64)

    y_raw = bunch.target
    y = pd.factorize(y_raw)[0] if y_raw is not None else None

    X, y = preprocess(X, y, max_samples=max_samples)
    return Dataset(
        name=name, X=X, y=y,
        meta={
            "source": "openml",
            "data_id": entry["data_id"],
            "domain": entry["domain"],
            "feature_names": [str(c) for c in df.columns],
        },
    )


def load_all_openml(
    names: list[str] | None = None,
    max_samples: int = MAX_SAMPLES_DEFAULT,
    on_error: str = "warn",
) -> list[Dataset]:
    """Load several catalog datasets; skip-and-warn on download failures."""
    out = []
    for name in names or list(OPENML_CATALOG):
        try:
            out.append(load_openml(name, max_samples=max_samples))
        except Exception as e:
            if on_error == "raise":
                raise
            print(f"[warn] failed to load {name!r}: {e}")
    return out
