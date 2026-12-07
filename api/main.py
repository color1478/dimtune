"""FastAPI ML server — the inference layer behind the Spring Boot backend.

Run:  uvicorn api.main:app --reload   ->  http://localhost:8000

Pages
    GET  /                 DimTune studio - the one-page interactive app
Service endpoints (docs/DESIGN.md §7)
    POST /intent           natural language -> metric weights
    POST /analyze          CSV upload + intent -> tuned embedding + metrics
    POST /report           CSV upload + intent -> full interactive HTML report
Studio endpoints (JSON, consumed by assets/studio.js)
    GET  /api/catalog      datasets, search space, colour tokens
    POST /api/session      pick a dataset (built-in / OpenML / upload) -> session id
    POST /api/candidates   the grid configs a run will compare
    POST /api/evaluate     one config -> metrics, reward, thumbnail
    POST /api/explain      one config -> scatter + cluster explanations
    POST /api/recommend    let the trained CQL policy pick a config
    POST /api/policy       RL prediction: walk, predicted config, preference
                           scores (mode="hybrid": RL warm-start -> BO)

The studio evaluates configs one at a time so the page can show progress and
let the user pivot between candidates without recomputing the whole run.
"""
from __future__ import annotations

import io
import json
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dimtune.cache import EmbeddingCache
from dimtune.data import OPENML_CATALOG, Dataset, load_dataset, preprocess
from dimtune.data.dataset import _BUILTIN
from dimtune.dr.methods import SEARCH_SPACES
from dimtune.intent import RuleBasedExtractor, normalize_weights
from dimtune.interpret import TemplateInterpreter
from dimtune.metrics import weighted_reward
from dimtune.metrics.quality import METRIC_NAMES
from dimtune.rl.env import ACTIONS, default_params
from dimtune.rl.rollout import hybrid_search, rl_rollout
from dimtune.rl.state import STATE_DIM, build_state, meta_features
from dimtune.viz import (
    ASSETS,
    describe_dataset,
    build_payload,
    build_report,
    evaluate_config,
    explain_config,
    feature_profile,
    feature_relations,
    find_clusters,
    label_palette,
    render_tokens,
    select_candidates,
    subsample,
    thumb_colors,
)
from dimtune.viz.pipeline import DEFAULT_THUMB_POINTS

app = FastAPI(title="DimTune ML Server", version="0.2.0")
app.mount("/assets", StaticFiles(directory=str(ASSETS)), name="assets")

CACHE = EmbeddingCache(Path("cache_store"))
INTENT = RuleBasedExtractor()  # swap for LLMExtractor() in production
POLICY_PATH = Path("models/cql_policy.pt")
INTERPRETER = TemplateInterpreter()  # swap for an LLM-backed interpreter once one is connected
_AGENT = None

#: Datasets held for the studio, keyed by session id. In-process and bounded —
#: this is a single-node ML server, not a horizontally scaled service.
MAX_SESSIONS = 8
SESSIONS: "OrderedDict[str, dict]" = OrderedDict()


def get_agent():
    """The trained policy, or None when there is none (or it predates the v2
    state/action space — a v1 checkpoint is refused, never half-loaded)."""
    global _AGENT
    if _AGENT is None and POLICY_PATH.exists():
        from dimtune.rl.agent import DiscreteCQLAgent

        try:
            agent = DiscreteCQLAgent.from_checkpoint(str(POLICY_PATH))
        except ValueError:
            return None
        if (agent.state_dim, agent.n_actions) == (STATE_DIM, ACTIONS):
            _AGENT = agent
    return _AGENT


def _require_agent():
    agent = get_agent()
    if agent is None:
        raise HTTPException(400, "No trained v2 policy (models/cql_policy.pt). "
                                 "Run scripts/train_cql.py first.")
    return agent


# ---------------------------------------------------------------------------
# Existing service endpoints
# ---------------------------------------------------------------------------
class IntentRequest(BaseModel):
    text: str


@app.post("/intent")
def extract_intent(req: IntentRequest) -> dict:
    return {"weights": INTENT.extract(req.text)}


def _dataset_from_csv(raw: bytes, filename: str, label_column: str) -> Dataset:
    df = pd.read_csv(io.BytesIO(raw))
    y = None
    if label_column and label_column in df.columns:
        y = df.pop(label_column).to_numpy()
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] < 2:
        raise HTTPException(400, "Fewer than two numeric columns - nothing to reduce.")
    X, y = preprocess(num.to_numpy(), y)
    return Dataset(
        name=f"upload:{filename}", X=X, y=y,
        meta={"source": "upload", "feature_names": [str(c) for c in num.columns]},
    )


def _tune(ds: Dataset, weights: dict, steps: int) -> tuple[str, dict, float]:
    """The policy's pick (method, params, reward). Without a trained policy,
    falls back to the best per-method default — the G2 manual baseline."""
    agent = get_agent()
    if agent is None:
        scored = [(m, default_params(m),
                   weighted_reward(CACHE.metrics_or_compute(ds, m, default_params(m)), weights))
                  for m in SEARCH_SPACES]
        return max(scored, key=lambda t: t[2])
    out = rl_rollout(agent, ds, weights, CACHE, budget=max(1, steps))
    method, params = out["best_config"]
    return method, dict(params), out["best_reward"]


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    intent_text: str = Form(""),
    label_column: str = Form(""),
    steps: int = Form(8),
) -> dict:
    ds = _dataset_from_csv(await file.read(), file.filename, label_column)
    weights = INTENT.extract(intent_text) if intent_text else normalize_weights({})
    method, params, best_R = _tune(ds, weights, steps)
    record = CACHE.get_or_compute(ds, method, params)
    return {
        "method": method,
        "params": params,
        "weights": weights,
        "metrics": record["metrics"],
        "reward": best_R,
        "embedding": record["embedding"].tolist(),
        "labels": ds.y.tolist() if ds.y is not None else None,
    }


@app.post("/report", response_class=HTMLResponse)
async def report(
    file: UploadFile = File(...),
    intent_text: str = Form(""),
    label_column: str = Form(""),
    steps: int = Form(8),
    per_method: int = Form(3),
) -> HTMLResponse:
    """The same tuning run as /analyze, returned as the static HTML report.

    `per_method` controls how many grid configs enter the model-comparison panel —
    every extra config is a real DR run on a cache miss, so keep it small for
    an interactive request. For an incremental, clickable version use `/`.
    """
    ds = _dataset_from_csv(await file.read(), file.filename, label_column)
    weights = INTENT.extract(intent_text) if intent_text else normalize_weights({})
    method, params, _ = _tune(ds, weights, steps)
    payload = build_payload(
        ds, weights, CACHE,
        intent_text=intent_text,
        candidates=select_candidates(per_method=per_method),
        recommended=(method, params),
        selected_by="cql_policy",
    )
    return HTMLResponse(build_report(payload))


# ---------------------------------------------------------------------------
# Studio page
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def studio() -> FileResponse:
    return FileResponse(ASSETS / "studio.html", media_type="text/html")


@app.get("/tokens.css")
def tokens_css() -> Response:
    """The palette as CSS custom properties — same values the static report
    inlines, so the studio and the report are the same design system."""
    from dimtune.viz.palette import as_css_vars

    return Response(":root, .viz-root {\n  color-scheme: light;\n" + as_css_vars() + "\n}",
                    media_type="text/css")


@app.get("/api/catalog")
def catalog() -> dict:
    return {
        "builtin": sorted(_BUILTIN),
        "openml": [{"name": n, **{k: e[k] for k in ("domain", "shape")}}
                   for n, e in OPENML_CATALOG.items()],
        "search_space": SEARCH_SPACES,
        "defaults": {m: default_params(m) for m in SEARCH_SPACES},
        "metrics": METRIC_NAMES,
        "tokens": render_tokens(),
        "policy_available": get_agent() is not None,
    }


def _open_session(ds: Dataset) -> dict:
    """Register a dataset and fix the thumbnail colour key for its whole life.

    Thumbnails must not repaint when the user pivots between candidates, so the
    key is decided once: true labels when they exist, otherwise the clustering
    of the PCA embedding (always available, cheap, deterministic).
    """
    tidx = subsample(ds.n, DEFAULT_THUMB_POINTS)
    if ds.y is not None:
        fallback = np.zeros(ds.n, dtype=int)
    else:
        pca = np.asarray(CACHE.get_or_compute(ds, "pca", {})["embedding"])
        fallback, _ = find_clusters(pca)
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = {"dataset": ds, "thumb_idx": tidx,
                     "thumb_colors": thumb_colors(ds, tidx, fallback),
                     "explained": {}}
    SESSIONS.move_to_end(sid)
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.popitem(last=False)
    return {"session_id": sid, **SESSIONS[sid]}


def _session(session_id: str) -> dict:
    if session_id not in SESSIONS:
        raise HTTPException(404, "Session expired. Load the data again.")
    SESSIONS.move_to_end(session_id)
    return SESSIONS[session_id]


@app.post("/api/session")
async def open_session(
    dataset: str = Form(""),
    label_column: str = Form(""),
    file: Optional[UploadFile] = File(None),
) -> dict:
    """Load a built-in / OpenML dataset, or an uploaded CSV, into a session."""
    if file is not None and file.filename:
        ds = _dataset_from_csv(await file.read(), file.filename, label_column)
    elif dataset:
        try:
            ds = load_dataset(dataset)
        except Exception as e:  # OpenML download failure, unknown name, ...
            raise HTTPException(400, f"Could not load dataset '{dataset}': {e}")
    else:
        raise HTTPException(400, "Provide either a dataset name or a CSV file.")

    sess = _open_session(ds)
    slots, other = label_palette(ds.y)
    return {
        "session_id": sess["session_id"],
        "dataset": describe_dataset(ds.X, ds.y, ds.name, ds.meta),
        "label_slots": slots,
        "label_other": other,
    }


class ProfileRequest(BaseModel):
    session_id: str


@app.post("/api/profile")
def profile(req: ProfileRequest) -> dict:
    """Variable distributions and correlations for the raw data.

    No projection involved: this is what the dataset looks like before any
    dimensionality reduction, so the studio can show it the moment a dataset
    is picked. Rows are grouped by the true labels when there are any — the
    cluster-grouped version comes from /api/explain once a config is shown.
    """
    sess = _session(req.session_id)
    ds = sess["dataset"]
    groups = (ds.y if ds.y is not None else np.zeros(ds.n, dtype=int))
    codes = pd.Categorical(groups).codes.astype(int)
    names = ds.meta.get("feature_names")
    return {
        "grouped_by": "label" if ds.y is not None else "none",
        "group_labels": [_plain_label(v) for v in pd.Categorical(groups).categories],
        "features": feature_profile(ds.X, codes, names),
        "relations": feature_relations(ds.X, codes, names),
    }


def _plain_label(v):
    import numpy as _np

    if isinstance(v, (_np.integer,)):
        return int(v)
    if isinstance(v, (_np.floating,)):
        return float(v)
    return str(v)


class CandidateRequest(BaseModel):
    methods: Optional[list[str]] = None
    per_method: int = 3


@app.post("/api/candidates")
def candidates(req: CandidateRequest) -> dict:
    configs = select_candidates(req.methods or None, max(1, min(req.per_method, 48)))
    return {"configs": [{"method": m, "params": p} for m, p in configs]}


class ConfigRequest(BaseModel):
    session_id: str
    method: str
    params: dict[str, Any] = {}
    weights: dict[str, float] = {}


def _snap_params(method: str, params: dict) -> dict:
    """Force a client-supplied config onto the grid.

    Two reasons this is not optional. It is the trust boundary for anything the
    browser sends; and the cache key is a JSON dump, so `min_dist=0` from a
    <select> and `min_dist=0.0` from the grid would hash differently and
    silently recompute the same embedding as a separate candidate.
    """
    space = SEARCH_SPACES[method]
    dflt = default_params(method)
    out = {}
    for key, values in space.items():
        v = params.get(key, dflt[key])
        try:
            fv = float(v)
            out[key] = min(values, key=lambda c: abs(float(c) - fv))
        except (TypeError, ValueError):
            out[key] = v if v in values else dflt[key]
    return out


def _checked(req: ConfigRequest) -> tuple[dict, dict]:
    if req.method not in SEARCH_SPACES:
        raise HTTPException(400, f"Unknown method: {req.method}")
    return _session(req.session_id), _snap_params(req.method, req.params)


@app.post("/api/evaluate")
def evaluate(req: ConfigRequest) -> dict:
    sess, params = _checked(req)
    return evaluate_config(
        sess["dataset"], req.method, params,
        normalize_weights(req.weights), CACHE,
        thumb_idx=sess["thumb_idx"], thumb_colors=sess["thumb_colors"],
    )


@app.post("/api/explain")
def explain(req: ConfigRequest) -> dict:
    """Clustering + per-point reliability for one config.

    Memoized per session: pivoting back and forth between two candidates is a
    normal reading pattern and shouldn't re-run k-NN over the raw matrix.
    """
    sess, params = _checked(req)
    key = json.dumps([req.method, params], sort_keys=True)
    if key not in sess["explained"]:
        detail = explain_config(sess["dataset"], req.method, params, CACHE)
        detail.pop("assignment", None)  # numpy array, not part of the wire format
        sess["explained"][key] = detail
    return sess["explained"][key]


class RecommendRequest(BaseModel):
    session_id: str
    weights: dict[str, float] = {}
    steps: int = 8


@app.post("/api/recommend")
def recommend(req: RecommendRequest) -> dict:
    """Let the trained CQL policy walk the grid and report its pick."""
    _require_agent()
    sess = _session(req.session_id)
    method, params, reward = _tune(sess["dataset"], normalize_weights(req.weights), req.steps)
    return {"method": method, "params": params, "reward": reward}


class PolicyRequest(BaseModel):
    session_id: str
    weights: dict[str, float] = {}
    steps: int = 8
    configs: list[dict[str, Any]] = []   # candidates to score: [{method, params}]
    mode: str = "rl"                     # "rl" | "hybrid" (RL warm-start -> BO)
    budget: int = 12                     # hybrid only: total evaluations


@app.post("/api/policy")
def policy(req: PolicyRequest) -> dict:
    """The RL prediction the browser panel visualizes.

    Three things in one round trip:
      - `predicted`: where the trained CQL policy lands after walking the grid
        for the given intent weights — its guess at what the user wants;
      - `trajectory`: every config it visited on the way (the walk is what
        makes the prediction explainable — the browser draws it as a path);
      - `scores`: per supplied candidate, the policy's estimate of how close
        that config is to the best reachable one (higher = preferred).

    The walk ends when the policy COMMITs (v2: STAY is a real action), or, as
    a display safeguard, on the first revisit. `mode="hybrid"` continues with
    Optuna TPE seeded by the walk's best configs for `budget` evaluations in
    total — on a user upload every evaluation is a real DR run, so it is
    opt-in (the studio keeps the fast RL-only default).
    """
    if req.mode not in ("rl", "hybrid"):
        raise HTTPException(400, f"Unknown mode: {req.mode}")
    agent = _require_agent()
    sess = _session(req.session_id)
    ds = sess["dataset"]
    weights = normalize_weights(req.weights)

    steps = max(1, min(req.steps, 30))
    if req.mode == "hybrid":
        out = hybrid_search(agent, ds, weights, CACHE, budget=max(2, min(req.budget, 40)),
                            rl_steps=steps)
        walk, bo_history = out["rl"], out["bo_history"]
    else:
        out = walk = rl_rollout(agent, ds, weights, CACHE, budget=steps + 1,
                                stop_on_revisit=True)
        bo_history = []
    trajectory = [{"method": m, "params": dict(p), "reward": r} for m, p, r in walk["visited"]]
    best_method, best_params = out["best_config"]

    # --- preference scores over the candidate set --------------------------
    # v2 Q values are *future improvement* of the normalized best-so-far score
    # minus evaluation cost, so V(s) = max_a Q(s, a) at a fresh state on a
    # config estimates the gap to the best reachable config. 1 - V reads as the
    # policy's estimate of that config's normalized quality: higher = preferred.
    if "phi" not in sess:
        sess["phi"] = meta_features(ds.X, ds.y)
    phi = sess["phi"]
    interaction = agent.meta.get("interaction", True)
    scores = []
    for cfg in req.configs:
        method = cfg.get("method")
        if method not in SEARCH_SPACES:
            continue
        params = _snap_params(method, cfg.get("params") or {})
        r = weighted_reward(CACHE.metrics_or_compute(ds, method, params), weights)
        state = build_state(phi, weights, method, params, r, 0.0, best_reward=r,
                            interaction=interaction)
        v = float(agent.q_values(state).max())
        scores.append({"method": method, "params": params, "q": 1.0 - v})

    return {
        "mode": req.mode,
        "predicted": {"method": best_method, "params": dict(best_params),
                      "reward": float(out["best_reward"])},
        "trajectory": trajectory,
        "committed": walk["committed"],
        "converged": walk["converged"],   # walk ended on COMMIT or a revisit
        "bo_history": bo_history,
        "scores": scores,
    }


class InterpretRequest(BaseModel):
    facts: dict[str, Any]


@app.post("/api/interpret")
def interpret(req: InterpretRequest) -> dict:
    """Plain-language reading of the shown config, from computed values only."""
    return INTERPRETER.interpret(req.facts)
