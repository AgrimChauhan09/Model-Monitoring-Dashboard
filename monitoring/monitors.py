"""Arize-style managed and custom monitors, evaluated with Evidently drift results and model metrics."""
from __future__ import annotations

import uuid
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
STATUS_ORDER = {"Triggered": 0, "No Data": 1, "Healthy": 2, "Muted": 3}
CUSTOM_METRICS = md.ALL_METRICS + ["PSI", "Percent Empty", "New Values"]
DRIFT_METHODS = {"PSI": "psi", "JS Distance": "jensenshannon", "KL Divergence": "kl_div"}
WINDOW_UNITS = {"hours": "h", "days": "D", "weeks": "W"}
OPERATORS = {">": "above", ">=": "at or above", "<": "below", "<=": "at or below"}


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
    threshold_text: str = ""
    monitor_id: str | None = None


cached_drift = st.cache_data(show_spinner=False)(er.run_drift)


def drift_report(data: md.ModelData, ref: pd.DataFrame, cur: pd.DataFrame, method: str = "psi") -> tuple[dict | None, dict]:
    """Evidently drift for every usable feature plus the prediction label."""
    if ref.empty or cur.empty:
        return None, {}
    usable, skipped = md.drift_columns(data.features + [md.PRED], ref, cur)
    if not usable:
        return None, skipped
    num = [c for c in usable if c in data.numerical]
    cat = [c for c in usable if c not in num]
    result = cached_drift(ref[usable], cur[usable], num, cat, 0.5, method, method)
    return result, skipped


def _compare(value: float, operator: str, threshold: float) -> bool:
    return {">": value > threshold, ">=": value >= threshold, "<": value < threshold, "<=": value <= threshold}[operator]


def _status(value, operator: str, threshold: float) -> str:
    if value is None or pd.isna(value):
        return "No Data"
    return "Triggered" if _compare(value, operator, threshold) else "Healthy"


# --------------------------------------------------------------------------- custom drift monitors
def new_drift_monitor() -> dict:
    return {
        "id": uuid.uuid4().hex[:8], "kind": "drift", "name": "", "version": "All versions",
        "dimension": md.PRED, "metric": "PSI",
        "window_value": 3, "window_unit": "weeks", "delay_hours": 0,
        "baseline": {"type": "model"},
        "threshold_type": "single", "operator": ">", "threshold": PSI_THRESHOLD,
        "lower": 0.0, "upper": PSI_THRESHOLD, "min_volume": 1,
        "notes": "", "muted": False, "audit_log": [],
    }


def is_drift_monitor(mon: dict) -> bool:
    return mon.get("kind") == "drift"


def window_delta(mon: dict) -> pd.Timedelta:
    return pd.Timedelta(int(mon["window_value"]), unit=WINDOW_UNITS[mon["window_unit"]])


def threshold_text(mon: dict) -> str:
    if mon.get("threshold_type") == "range":
        return f"outside {mon['lower']:g} – {mon['upper']:g}"
    return f"{mon['operator']} {mon['threshold']:g}"


def window_text(mon: dict) -> str:
    delay = int(mon.get("delay_hours", 0))
    return f"last {mon['window_value']} {mon['window_unit']}" + (f", delayed {delay}h" if delay else "")


def monitor_baseline(model: dict, mon: dict) -> dict:
    b = mon.get("baseline", {"type": "model"})
    return model.get("baseline", {}) if b.get("type") == "model" else b


def drift_monitor_status(mon: dict, value: float | None, volume: int) -> str:
    if mon.get("muted"):
        return "Muted"
    if value is None or pd.isna(value) or volume < int(mon.get("min_volume", 1)):
        return "No Data"
    if mon.get("threshold_type") == "range":
        return "Triggered" if value < float(mon["lower"]) or value > float(mon["upper"]) else "Healthy"
    return "Triggered" if _compare(value, mon["operator"], float(mon["threshold"])) else "Healthy"


def monitor_frames(data: md.ModelData, model: dict, mon: dict,
                   current_start=None) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    prod = md.filter_version(data.env("production"), mon.get("version"))
    ref, desc = md.baseline_frame(data, monitor_baseline(model, mon), current_start=current_start)
    return md.filter_version(ref, mon.get("version")), prod, desc


def _anchor(prod: pd.DataFrame, mon: dict) -> pd.Timestamp | None:
    ext = md.time_extent(prod)
    return None if ext is None else ext[1] - pd.Timedelta(hours=int(mon.get("delay_hours", 0)))


def drift_monitor_value(data: md.ModelData, model: dict, mon: dict) -> dict:
    """Current value of a drift monitor: primary window ends at the latest production timestamp minus the delay."""
    prod = md.filter_version(data.env("production"), mon.get("version"))
    col = mon["dimension"]
    anchor = _anchor(prod, mon)
    if anchor is None or col not in prod.columns:
        return {"value": None, "volume": 0, "baseline": "", "baseline_rows": 0, "start": None, "end": None}
    start = anchor - window_delta(mon)
    ref, _, desc = monitor_frames(data, model, mon, current_start=start)
    cur = prod[(prod[md.TS] > start) & (prod[md.TS] <= anchor)]
    value = cached_value_drift(ref, cur, col, col in data.numerical, DRIFT_METHODS[mon["metric"]])
    return {"value": value, "volume": len(cur), "baseline": desc, "baseline_rows": len(ref), "start": start, "end": anchor}


cached_value_drift = st.cache_data(show_spinner=False)(er.value_drift)
cached_rolling_drift = st.cache_data(show_spinner=False)(er.rolling_value_drift)


def drift_monitor_history(data: md.ModelData, model: dict, mon: dict, points: int = 30,
                          window: pd.Timedelta | None = None) -> pd.DataFrame:
    """Monitor value at each daily evaluation over the most recent `points` days of production data.

    With `window` set (Real Time Data) each point uses only that much data instead of the monitor's window."""
    prod = md.filter_version(data.env("production"), mon.get("version"))
    col = mon["dimension"]
    anchor = _anchor(prod, mon)
    if anchor is None or col not in prod.columns:
        return pd.DataFrame(columns=["end", "volume", "drift", "status"])
    start = anchor - window_delta(mon)
    ref, _, _ = monitor_frames(data, model, mon, current_start=start)
    if ref.empty:
        return pd.DataFrame(columns=["end", "volume", "drift", "status"])
    first = md.time_extent(prod)[0]
    ends = [e for e in pd.date_range(end=anchor, periods=points, freq="D") if e >= first]
    hist = cached_rolling_drift(ref, prod, col, col in data.numerical, md.TS, ends, window or window_delta(mon),
                                DRIFT_METHODS[mon["metric"]])
    hist["status"] = [drift_monitor_status({**mon, "muted": False}, v, n) for v, n in zip(hist["drift"], hist["volume"])]
    return hist


def audit_changes(old: dict, new: dict) -> list[str]:
    fields = ["name", "version", "dimension", "metric", "window_value", "window_unit", "delay_hours", "baseline",
              "threshold_type", "operator", "threshold", "lower", "upper", "min_volume", "notes", "muted"]
    return [f"{f}: {old.get(f)!r} → {new.get(f)!r}" for f in fields if old.get(f) != new.get(f)]


def save_custom_monitor(model: dict, mon: dict, action: str, changes: list[str] | None = None) -> None:
    entry = {"at": datetime.now().astimezone().isoformat(timespec="seconds"), "action": action, "changes": changes or []}
    mon = {**mon, "audit_log": mon.get("audit_log", []) + [entry]}
    customs = [c for c in model.get("custom_monitors", []) if c.get("id") != mon["id"]]
    registry.update_model(model["id"], custom_monitors=customs + [mon])


def delete_custom_monitor(model: dict, monitor_id: str) -> None:
    registry.update_model(model["id"], custom_monitors=[c for c in model.get("custom_monitors", [])
                                                         if c.get("id") != monitor_id])


# --------------------------------------------------------------------------- evaluation
@st.cache_data(show_spinner="Evaluating monitors…")
def _evaluate(model: dict, signature: tuple) -> list[dict]:
    data = md.load_model_data(model)
    window = md.evaluation_window(data, EVALUATION_DAYS)
    current_start = window[md.TS].min() if len(window) and window[md.TS].notna().any() else None
    ref, baseline_desc = md.baseline_frame(data, model.get("baseline"), current_start=current_start)
    cur = window
    drift, skipped = drift_report(data, ref, cur)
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
        if is_drift_monitor(c):
            res = drift_monitor_value(data, model, c)
            value = None if res["value"] is None else float(res["value"])
            out.append(Monitor(model["id"], model["name"], c["name"], "Drift", c["metric"], c["dimension"],
                               c.get("operator", ">"), float(c.get("threshold", 0)), value,
                               drift_monitor_status(c, value, res["volume"]),
                               f"{window_text(c)} vs {res['baseline']}", False, threshold_text(c), c["id"]))
            continue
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
