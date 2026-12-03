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

    def has_training_predictions(self) -> bool:
        df = self.envs.get("training")
        return df is not None and len(df) > 0


@st.cache_data(show_spinner=False)
def _load_files(signature: tuple) -> pd.DataFrame | None:
    frames = [loader.read_records(str(registry.resolve(p))) for p, mtime in signature if mtime is not None]
    return pd.concat(frames, ignore_index=True) if frames else None


def _predicted_class_score(df: pd.DataFrame, info: loader.ScoreInfo) -> pd.Series:
    lookup = dict(zip(info.class_names, info.score_columns))
    scores = df[info.score_columns].to_numpy()
    col_idx = {c: i for i, c in enumerate(info.score_columns)}
    idx = df["predicted_label"].map(lambda lbl: col_idx.get(lookup.get(lbl), -1)).to_numpy(dtype=int)
    out = np.full(len(df), np.nan)
    hit = idx >= 0
    out[hit] = scores[np.flatnonzero(hit), idx[hit]]
    return pd.Series(out, index=df.index)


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


def actuals_frame(data: ModelData) -> pd.DataFrame:
    """Delayed actuals as a table (used when Training has no prediction file)."""
    if data.actuals is None or not len(data.actuals):
        return pd.DataFrame()
    df = data.actuals.copy()
    key = data.key if data.key and data.key in df.columns else next(
        (c for c in df.columns if c.lower() == "prediction_id"), None)
    if key is None:
        return pd.DataFrame()
    df[TS] = loader.parse_id_date(df[key])
    if data.actual_label_column and data.actual_label_column in df.columns:
        df[ACTUAL] = df[data.actual_label_column].astype(str)
    elif ACTUAL not in df.columns:
        df[ACTUAL] = np.nan
    df[PRED] = np.nan
    df[PRED_SCORE] = np.nan
    return df


def performance_frame(data: ModelData, env: str) -> tuple[pd.DataFrame, str | None]:
    """Production = predictions (+ joined actuals). Training = training predictions + actuals, or actuals alone."""
    df = data.env(env)
    if env != "training" or len(df):
        return df, None
    actuals = actuals_frame(data)
    if actuals.empty:
        return df, None
    return actuals, "No training predictions are registered. Showing delayed actuals (joined on prediction_id when you view Production)."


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
        if f["column"] not in df.columns:
            continue
        hit = df[f["column"]].astype(str).isin([str(v) for v in f["values"]])
        mask &= hit if f["op"] == "is" else ~hit
    return df[mask]


def version_column(df: pd.DataFrame) -> str | None:
    return next((c for c in df.columns if c.lower() in ("model_version", "version")), None)


def model_versions(df: pd.DataFrame) -> list[str]:
    col = version_column(df)
    return sorted(df[col].dropna().astype(str).unique()) if col else []


def filter_version(df: pd.DataFrame, version: str | None) -> pd.DataFrame:
    col = version_column(df)
    if not version or version == "All versions" or col is None:
        return df
    return df[df[col].astype(str) == version]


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
MODEL_BASELINE_DEFAULT = {"type": "model", "env": "production", "weeks": 2, "delay_days": 3}


def normalize_baseline(baseline: dict | None) -> dict:
    """Model Baseline (saved on the model) or Custom Baseline (fixed range); older configs map to the default."""
    b = dict(baseline or {})
    if b.get("type") == "custom" and b.get("start") and b.get("end"):
        return {"env": "production", **b}
    if b.get("type") == "training" or (b.get("type") == "model" and b.get("env") == "training"):
        return {"type": "model", "env": "training"}
    if b.get("type") == "model":
        return {**MODEL_BASELINE_DEFAULT, **b}
    return dict(MODEL_BASELINE_DEFAULT)


def baseline_label(baseline: dict | None) -> str:
    b = normalize_baseline(baseline)
    if b["type"] == "custom":
        return f"{b['env'].title()} {b['start']} → {b['end']}"
    if b["env"] == "training":
        return "Training environment"
    weeks, delay = int(b["weeks"]), int(b["delay_days"])
    return f"{weeks} week{'s' * (weeks != 1)} of production data, {delay} day{'s' * (delay != 1)} ago"


def baseline_sentence(baseline: dict | None) -> str:
    """Arize wording used in the monitor form, e.g. 'Production for 2 weeks delayed by 3 days'."""
    b = normalize_baseline(baseline)
    if b["type"] == "custom":
        return f"{b['env'].title()} from {b['start']} to {b['end']}"
    if b["env"] == "training":
        return "Training environment"
    weeks, delay = int(b["weeks"]), int(b["delay_days"])
    return f"Production for {weeks} week{'s' * (weeks != 1)} delayed by {delay} day{'s' * (delay != 1)}"


def baseline_frame(data: ModelData, baseline: dict | None,
                   current_start=None) -> tuple[pd.DataFrame, str]:
    """Rows of the baseline dataset.

    Production model baselines are `weeks` of data ending `delay_days` before the
    current window *starts*, so baseline and current never overlap (Arize delayed baseline).
    `current_start` should be the first timestamp in the current / evaluation window.
    """
    b = normalize_baseline(baseline)
    df = data.env(b["env"])
    if df.empty:
        return df, baseline_label(b)
    if b["type"] == "custom":
        return apply_filters(df, [], b["start"], b["end"]), baseline_label(b)
    if b["env"] == "training":
        return df, baseline_label(b)
    extent = time_extent(df)
    if extent is None:
        return df, baseline_label(b)
    anchor = pd.Timestamp(current_start) if current_start is not None else extent[1]
    hi = anchor - pd.Timedelta(days=int(b["delay_days"]))
    lo = hi - pd.Timedelta(weeks=int(b["weeks"]))
    return df[(df[TS] > lo) & (df[TS] <= hi)], f"{baseline_label(b)} ({lo:%b %d} – {hi:%b %d})"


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
    """Latest `days` of production timestamps, inclusive of the day `days` back (Arize week)."""
    prod = data.env("production")
    extent = time_extent(prod)
    if extent is None:
        return prod
    return prod[prod[TS] >= extent[1] - pd.Timedelta(days=days)]
