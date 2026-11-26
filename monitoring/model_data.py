"""Per-model data access: environments, actuals join, filters, time buckets, metrics, slices, baselines."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from . import loader, registry

TS = "__timestamp"
PRED = "__prediction_label"
ACTUAL = "__actual_label"
PRED_SCORE = "__prediction_score"
RESERVED = [TS, PRED, ACTUAL, PRED_SCORE, "predicted_label", "predicted_level", "expected_level_truncated"]
DISPLAY = {PRED: "prediction label", ACTUAL: "actual label", PRED_SCORE: "prediction score"}

PERFORMANCE_METRICS = [
    "Accuracy", "Macro Precision", "Macro Recall", "Macro F1",
    "Micro Precision", "Micro Recall", "Micro F1", "Weighted F1",
]
VOLUME_METRICS = ["Prediction Score Average", "Prediction Volume", "Actuals Volume", "Percent With Actuals"]
ALL_METRICS = PERFORMANCE_METRICS + VOLUME_METRICS
IDENTICAL_REASON = "single identical value in baseline and current"
GRANULARITY = {"auto": None, "hour": "h", "day": "D", "week": "W-MON"}


@dataclass
class ModelData:
    model: dict
    envs: dict[str, pd.DataFrame | None]
    key: str | None
    info: loader.ScoreInfo | None
    features: list[str]
    numerical: list[str]
    categorical: list[str]
    timestamp_column: str | None
    actuals: pd.DataFrame | None
    actual_label_column: str | None
    issues: list[str] = field(default_factory=list)

    @property
    def available_envs(self) -> list[str]:
        return [e for e, df in self.envs.items() if df is not None and len(df)]

    def env(self, name: str) -> pd.DataFrame:
        df = self.envs.get(name)
        return df if df is not None else pd.DataFrame()


@st.cache_data(show_spinner=False)
def _load_files(signature: tuple) -> pd.DataFrame | None:
    frames = [loader.read_records(str(registry.resolve(p))) for p, mtime in signature if mtime is not None]
    return pd.concat(frames, ignore_index=True) if frames else None


def _predicted_class_score(df: pd.DataFrame, info: loader.ScoreInfo) -> pd.Series:
    lookup = dict(zip(info.class_names, info.score_columns))
    scores = df[info.score_columns].to_numpy()
    col_idx = {c: i for i, c in enumerate(info.score_columns)}
    idx = df["predicted_label"].map(lambda lbl: col_idx.get(lookup.get(lbl)))
    return pd.Series(
        [scores[r, i] if i is not None and not pd.isna(i) else np.nan for r, i in enumerate(idx)], index=df.index
    )


def load_model_data(model: dict) -> ModelData:
    paths = [p for env in registry.ENVIRONMENTS for p in model["environments"].get(env, [])] + model.get("actuals", [])
    return _load_model_data(model, registry.file_signature(paths))


@st.cache_data(show_spinner="Loading model data…")
def _load_model_data(model: dict, signature: tuple) -> ModelData:
    issues, envs, info, key, raw_columns, ts_col = [], {}, None, None, [], None
    for env in registry.ENVIRONMENTS:
        paths = model["environments"].get(env, [])
        raw = _load_files(registry.file_signature(paths)) if paths else None
        if raw is None:
            envs[env] = None
            continue
        score_col = loader.find_score_column(raw)
        if score_col is None:
            issues.append(f"{env}: no per-class score column found; environment skipped.")
            envs[env] = None
            continue
        flat, env_info = loader.flatten_scores(raw, score_col)
        if info is not None and env_info.class_names != info.class_names:
            issues.append(f"{env}: class names differ from other environments.")
        info = info or env_info
        df = loader.derive_predictions(flat, env_info, model.get("prediction_label_rule", "argmax"),
                                       float(model.get("exceedance_threshold", 0.5)))
        ts_col = model.get("timestamp_column") if model.get("timestamp_column") in df.columns else None
        if ts_col is None:
            schema = loader.infer_schema(df)
            ts_col = next((c for c in schema.datetime_columns if "time" in c.lower()), None) or next(iter(schema.datetime_columns), None)
        df[TS] = pd.to_datetime(df[ts_col], utc=True, errors="coerce").dt.tz_localize(None) if ts_col else pd.NaT
        df[PRED] = df["predicted_label"].astype(str)
        df[PRED_SCORE] = _predicted_class_score(df, env_info)
        raw_columns = raw_columns or [c for c in raw.columns if c != score_col]
        envs[env] = df

    actuals_df, label_col = None, None
    actual_paths = model.get("actuals", [])
    if actual_paths:
        actuals_df = _load_files(registry.file_signature(actual_paths))
    first = next((df for df in envs.values() if df is not None), None)
    if first is not None:
        keys = loader.find_join_keys(first, actuals_df) if actuals_df is not None else []
        key = keys[0] if keys else next((c for c in raw_columns if c.lower() == "prediction_id"), None)
        if actuals_df is not None and keys:
            label_col = loader.find_actual_columns(actuals_df, key, info.class_names)["label"]
        for env, df in envs.items():
            if df is None:
                continue
            if label_col:
                labels = actuals_df[[key, label_col]].drop_duplicates(key).rename(columns={label_col: ACTUAL})
                df = df.merge(labels, on=key, how="left")
            else:
                df[ACTUAL] = np.nan
            envs[env] = df
        if actuals_df is not None and not keys:
            issues.append("Actuals share no column with predictions and cannot be joined.")

    features = [c for c in raw_columns if c not in (key, ts_col)]
    numerical, categorical = [], []
    if first is not None:
        for c in features:
            (numerical if pd.api.types.is_numeric_dtype(first[c]) else categorical).append(c)
    return ModelData(model, envs, key, info, features, numerical, categorical, ts_col, actuals_df, label_col, issues)


# --------------------------------------------------------------------------- filtering
def time_extent(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    ts = df[TS].dropna() if TS in df else pd.Series(dtype="datetime64[ns]")
    return (ts.min(), ts.max()) if len(ts) else None


def apply_filters(df: pd.DataFrame, filters: list[dict], start=None, end=None) -> pd.DataFrame:
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    if start is not None:
        mask &= df[TS] >= pd.Timestamp(start)
    if end is not None:
        mask &= df[TS] < pd.Timestamp(end) + pd.Timedelta(days=1)
    for f in filters:
        hit = df[f["column"]].astype(str).isin([str(v) for v in f["values"]])
        mask &= hit if f["op"] == "is" else ~hit
    return df[mask]


def filter_label(f: dict) -> str:
    col = DISPLAY.get(f["column"], f["column"])
    vals = ", ".join(map(str, f["values"][:3])) + ("…" if len(f["values"]) > 3 else "")
    return f"{col} {'is' if f['op'] == 'is' else 'is not'} {vals}"


# --------------------------------------------------------------------------- metrics
def compute_metric(df: pd.DataFrame, metric: str) -> float | None:
    if metric == "Prediction Volume":
        return float(len(df))
    if df.empty:
        return None
    if metric == "Actuals Volume":
        return float(df[ACTUAL].notna().sum())
    if metric == "Percent With Actuals":
        return float(df[ACTUAL].notna().mean())
    if metric == "Prediction Score Average":
        v = df[PRED_SCORE].mean()
        return None if pd.isna(v) else float(v)
    joined = df[df[ACTUAL].notna()]
    if joined.empty:
        return None
    y, p = joined[ACTUAL].astype(str), joined[PRED].astype(str)
    if metric == "Accuracy":
        return float(accuracy_score(y, p))
    average, kind = metric.split()
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average=average.lower(), zero_division=0)
    return float({"Precision": pr, "Recall": rc, "F1": f1}[kind])


def resolve_freq(start, end, granularity: str) -> str:
    if GRANULARITY.get(granularity):
        return GRANULARITY[granularity]
    span = pd.Timestamp(end) - pd.Timestamp(start)
    return "h" if span <= pd.Timedelta(days=3) else ("D" if span <= pd.Timedelta(days=120) else "W-MON")


def time_series(df: pd.DataFrame, metric: str, freq: str) -> pd.DataFrame:
    if df.empty or df[TS].isna().all():
        return pd.DataFrame(columns=["bucket", "volume", "value"])
    rows = []
    for bucket, part in df.groupby(pd.Grouper(key=TS, freq=freq)):
        rows.append({"bucket": bucket, "volume": len(part), "value": compute_metric(part, metric) if len(part) else None})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- slices
def slice_metrics(df: pd.DataFrame, feature: str, metric: str) -> pd.DataFrame:
    rows = []
    for value, part in df.groupby(df[feature].astype(str)):
        rows.append({"value": value, "volume": len(part), "metric": compute_metric(part, metric)})
    out = pd.DataFrame(rows)
    return out.sort_values("value", key=lambda s: s.map(loader._level_sort_key)) if len(out) else out


def worst_slices(df: pd.DataFrame, features: list[str], metric: str, max_cardinality: int = 60, top: int = 25) -> pd.DataFrame:
    """Slices whose removal improves the metric most (Arize 'Performance Insights')."""
    joined = df[df[ACTUAL].notna()]
    overall = compute_metric(joined, metric)
    if overall is None:
        return pd.DataFrame()
    rows = []
    for f in features:
        values = joined[f].astype(str)
        if values.nunique() > max_cardinality or values.nunique() < 2:
            continue
        for v in values.unique():
            rest = joined[values != v]
            without = compute_metric(rest, metric)
            if without:
                rows.append({"feature": f, "value": v, "volume": int((values == v).sum()),
                             "impact": (overall - without) / without})
    out = pd.DataFrame(rows)
    return out.sort_values("impact").head(top) if len(out) else out


# --------------------------------------------------------------------------- baselines
def drift_frames(data: ModelData, baseline: dict, current: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (baseline, current, description) for the configured baseline type."""
    prod = data.env("production")
    btype = baseline.get("type")
    if btype == "training":
        return data.env("training"), current, "Training environment"
    if btype == "production_slice":
        col = baseline["column"]
        if col not in prod.columns:
            return pd.DataFrame(), current, f"Production slice on missing column `{col}`"
        ref = prod[prod[col].astype(str) == str(baseline["baseline_value"])]
        cur = current[current[col].astype(str) == str(baseline["current_value"])]
        return ref, cur, f"Production where `{col}` = {baseline['baseline_value']} vs `{col}` = {baseline['current_value']}"
    if btype == "production_range" and baseline.get("start") and baseline.get("end"):
        ref = apply_filters(prod, [], baseline["start"], baseline["end"])
        return ref, current, f"Production {baseline['start']} → {baseline['end']}"
    extent = time_extent(current)
    if extent is None:
        return pd.DataFrame(), current, "Production (previous window)"
    ref = prod[prod[TS] < extent[0]]
    return ref, current, "Production data before the current window"


def drift_columns(features: list[str], ref: pd.DataFrame, cur: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    usable, skipped = [], {}
    for c in features:
        if c not in ref.columns or c not in cur.columns:
            skipped[c] = "missing in baseline or current"
            continue
        r, k = ref[c].astype(str), cur[c].astype(str)
        if r.nunique() <= 1 and k.nunique() <= 1 and set(r) == set(k):
            skipped[c] = IDENTICAL_REASON
        elif r.is_unique and k.is_unique and len(r) > 50:
            skipped[c] = "identifier-like (every value unique)"
        else:
            usable.append(c)
    return usable, skipped


def evaluation_window(data: ModelData, days: int = 7) -> pd.DataFrame:
    prod = data.env("production")
    extent = time_extent(prod)
    if extent is None:
        return prod
    return prod[prod[TS] > extent[1] - pd.Timedelta(days=days)]
