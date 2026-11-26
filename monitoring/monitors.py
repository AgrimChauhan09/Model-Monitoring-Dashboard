"""Arize-style managed and custom monitors, evaluated with Evidently drift results and model metrics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime

import pandas as pd
import streamlit as st

from . import evidently_reports as er
from . import model_data as md
from . import registry

PSI_THRESHOLD = 0.1
ACCURACY_THRESHOLD = 0.7
COVERAGE_THRESHOLD = 0.9
EVALUATION_DAYS = 7
STATUS_ORDER = {"Triggered": 0, "No Data": 1, "Healthy": 2}
CUSTOM_METRICS = md.ALL_METRICS + ["PSI", "Percent Empty", "New Values"]


@dataclass
class Monitor:
    model_id: str
    model_name: str
    name: str
    category: str
    metric: str
    dimension: str | None
    operator: str
    threshold: float
    value: float | None
    status: str
    detail: str
    managed: bool


cached_drift = st.cache_data(show_spinner=False)(er.run_drift)


def drift_report(data: md.ModelData, ref: pd.DataFrame, cur: pd.DataFrame, method: str = "psi",
                 baseline: dict | None = None) -> tuple[dict | None, dict]:
    """Evidently drift for every usable feature plus the prediction label."""
    if ref.empty or cur.empty:
        return None, {}
    split = (baseline or {}).get("column") if (baseline or {}).get("type") == "production_slice" else None
    usable, skipped = md.drift_columns([f for f in data.features if f != split] + [md.PRED], ref, cur)
    if split:
        skipped[split] = "column that defines the baseline/current slices"
    if not usable:
        return None, skipped
    num = [c for c in usable if c in data.numerical]
    cat = [c for c in usable if c not in num]
    result = cached_drift(ref[usable], cur[usable], num, cat, 0.5, method, method)
    return result, skipped


def _status(value, operator: str, threshold: float) -> str:
    if value is None or pd.isna(value):
        return "No Data"
    hit = value > threshold if operator == ">" else value < threshold
    return "Triggered" if hit else "Healthy"


@st.cache_data(show_spinner="Evaluating monitors…")
def _evaluate(model: dict, signature: tuple) -> list[dict]:
    data = md.load_model_data(model)
    window = md.evaluation_window(data, EVALUATION_DAYS)
    ref, cur, baseline_desc = md.drift_frames(data, model.get("baseline", {}), window)
    drift, skipped = drift_report(data, ref, cur, baseline=model.get("baseline", {}))
    scores = dict(zip(drift["table"]["column"], drift["table"]["drift_score"])) if drift else {}
    scores.update({c: 0.0 for c, reason in skipped.items() if reason == md.IDENTICAL_REASON})
    managed = model.get("managed_monitors", {})
    out: list[Monitor] = []

    def add(name, category, metric, dimension, operator, threshold, value, detail, is_managed=True):
        value = None if value is None or pd.isna(value) else float(value)
        out.append(Monitor(model["id"], model["name"], name, category, metric, dimension, operator, threshold,
                           value, _status(value, operator, threshold), detail, is_managed))

    no_actuals = "No actuals joined to production predictions in the evaluation window."
    if managed.get("performance"):
        acc = md.compute_metric(window, "Accuracy")
        add("Accuracy", "Performance", "Accuracy", None, "<", ACCURACY_THRESHOLD, acc,
            "" if acc is not None else no_actuals)
    if managed.get("drift"):
        for name, col in [("Prediction drift", md.PRED)] + [(f"{f} drift", f) for f in data.features]:
            detail = f"Baseline: {baseline_desc}"
            if col in skipped:
                detail = skipped[col] + (" (no distribution change)" if skipped[col] == md.IDENTICAL_REASON else "")
            elif col not in scores:
                detail = "No baseline data."
            add(name, "Drift", "PSI", col, ">", PSI_THRESHOLD, scores.get(col), detail)
    if managed.get("data_quality"):
        add("Percent of predictions with actuals", "Data Quality", "Percent With Actuals", None, "<",
            COVERAGE_THRESHOLD, md.compute_metric(window, "Percent With Actuals"), "")
        for f in data.features:
            add(f"{f} % empty", "Data Quality", "Percent Empty", f, ">", 0.0,
                cur[f].isna().mean() if len(cur) else None, "")
        for f in data.categorical:
            new = None
            if len(ref) and len(cur):
                new_values = sorted(set(cur[f].astype(str)) - set(ref[f].astype(str)))
                new = len(new_values)
            add(f"{f} new values", "Data Quality", "New Values", f, ">", 0.0, new,
                (f"Values absent from baseline: {', '.join(new_values[:5])}" if new else f"Baseline: {baseline_desc}")
                if new is not None else "No baseline data.")

    for c in model.get("custom_monitors", []):
        metric, dim = c["metric"], c.get("dimension")
        if metric == "PSI":
            value = scores.get(dim)
        elif metric == "Percent Empty":
            value = cur[dim].isna().mean() if len(cur) and dim in cur else None
        elif metric == "New Values":
            value = len(set(cur[dim].astype(str)) - set(ref[dim].astype(str))) if len(ref) and len(cur) and dim in cur else None
        else:
            value = md.compute_metric(window, metric)
        add(c["name"], c["category"], metric, dim, c["operator"], float(c["threshold"]), value, "Custom monitor", False)

    evaluated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    return [{**asdict(m), "evaluated_at": evaluated} for m in out]


def evaluate(model: dict) -> pd.DataFrame:
    paths = [p for env in model["environments"].values() for p in env] + model.get("actuals", [])
    rows = _evaluate(model, registry.file_signature(paths))
    df = pd.DataFrame(rows)
    if len(df):
        df["rank"] = df["status"].map(STATUS_ORDER)
        df = df.sort_values(["rank", "category", "name"]).drop(columns="rank")
    return df
