"""Thin wrappers around the Evidently 0.7.x API (Report / Dataset / DataDefinition).

Each function returns parsed values for the dashboard plus the rendered Evidently
HTML report so the native Evidently view can be embedded as well.
"""
from __future__ import annotations

import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from evidently import DataDefinition, Dataset, MulticlassClassification, Report
from evidently.metrics import ValueDrift
from evidently.presets import ClassificationPreset, DataDriftPreset, DataSummaryPreset


def _dataset(df: pd.DataFrame, numerical: list[str], categorical: list[str], **kwargs) -> Dataset:
    cols = list(dict.fromkeys(numerical + categorical))
    frame = df[cols].reset_index(drop=True).copy()
    for c in categorical:
        frame[c] = frame[c].astype(str)
    definition = DataDefinition(numerical_columns=numerical, categorical_columns=categorical, **kwargs)
    return Dataset.from_pandas(frame, data_definition=definition)


@contextmanager
def _quiet():
    """Evidently correlates columns that are constant in one window (0/0 in np.corrcoef) and sklearn warns
    about classes that are never predicted; both are expected for this data and do not change the results."""
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        yield


def _run(report: Report, current: Dataset, reference: Dataset | None):
    with _quiet():
        return report.run(current, reference)


def _metric_type(metric: dict) -> str:
    return metric["config"]["type"].split(":")[-1]


def _test_status_by_metric(snapshot_dict: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for t in snapshot_dict.get("tests", []):
        out.setdefault(t["metric_config"]["metric_id"], []).append(t)
    return out


def run_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numerical: list[str],
    categorical: list[str],
    drift_share: float = 0.5,
    num_method: str | None = None,
    cat_method: str | None = None,
) -> dict:
    preset = DataDriftPreset(
        columns=numerical + categorical,
        drift_share=drift_share,
        num_method=num_method,
        cat_method=cat_method,
    )
    report = Report([preset], include_tests=True)
    snapshot = _run(report, _dataset(current, numerical, categorical), _dataset(reference, numerical, categorical))
    d = snapshot.dict()
    tests = _test_status_by_metric(d)

    rows, summary = [], {}
    for m in d["metrics"]:
        mtype, cfg = _metric_type(m), m["config"]
        statuses = [t["status"] for t in tests.get(m["id"], [])]
        if mtype == "ValueDrift":
            rows.append(
                {
                    "column": cfg["column"],
                    "type": "numerical" if cfg["column"] in numerical else "categorical",
                    "method": cfg.get("method"),
                    "threshold": cfg.get("threshold"),
                    "drift_score": m["value"],
                    "drift_detected": "FAIL" in statuses,
                    "test_status": ", ".join(statuses) or "n/a",
                }
            )
        elif mtype == "DriftedColumnsCount":
            summary = {
                "drifted_count": int(m["value"]["count"]),
                "drifted_share": float(m["value"]["share"]),
                "drift_share_threshold": drift_share,
                "dataset_drift": "FAIL" in statuses,
            }
    table = pd.DataFrame(rows)
    summary["n_columns"] = len(table)
    return {"table": table, "summary": summary, "html": snapshot.get_html_str(as_iframe=False)}


def value_drift(reference: pd.DataFrame, current: pd.DataFrame, column: str, numerical: bool,
                method: str = "psi") -> float | None:
    """Evidently ValueDrift score of one column; None when either side has no values."""
    ref, cur = reference[[column]].dropna(), current[[column]].dropna()
    if ref.empty or cur.empty:
        return None
    if not numerical:
        ref, cur = ref.astype(str), cur.astype(str)
    if ref[column].nunique() == 1 and cur[column].nunique() == 1 and ref[column].iloc[0] == cur[column].iloc[0]:
        return 0.0
    num, cat = ([column], []) if numerical else ([], [column])
    snap = _run(Report([ValueDrift(column=column, method=method)]), _dataset(cur, num, cat), _dataset(ref, num, cat))
    value = snap.dict()["metrics"][0]["value"]
    return None if value is None else float(value)


def rolling_value_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    column: str,
    numerical: bool,
    ts_column: str,
    ends: list[pd.Timestamp],
    window: pd.Timedelta,
    method: str = "psi",
) -> pd.DataFrame:
    """Drift of the trailing `window` of `current` ending at each timestamp in `ends`, against `reference`."""
    cur = current[[column, ts_column]].sort_values(ts_column).reset_index(drop=True)
    ts = cur[ts_column].to_numpy()
    memo: dict[tuple[int, int], float | None] = {}
    rows = []
    for end in ends:
        lo = ts.searchsorted((end - window).to_datetime64(), side="right")
        hi = ts.searchsorted(pd.Timestamp(end).to_datetime64(), side="right")
        if hi <= lo:
            rows.append({"end": end, "volume": 0, "drift": None})
            continue
        if (lo, hi) not in memo:
            memo[(lo, hi)] = value_drift(reference, cur.iloc[lo:hi], column, numerical, method)
        rows.append({"end": end, "volume": hi - lo, "drift": memo[(lo, hi)]})
    return pd.DataFrame(rows, columns=["end", "volume", "drift"])


DATASET_METRICS = {
    "RowCount": "rows",
    "ColumnCount": "columns",
    "DuplicatedRowCount": "duplicated_rows",
    "DuplicatedColumnsCount": "duplicated_columns",
    "EmptyRowsCount": "empty_rows",
    "EmptyColumnsCount": "empty_columns",
    "ConstantColumnsCount": "constant_columns",
    "AlmostConstantColumnsCount": "almost_constant_columns",
    "AlmostDuplicatedColumnsCount": "almost_duplicated_columns",
}
COLUMN_METRICS = {"MissingValueCount": "missing_share", "MinValue": "min", "MaxValue": "max", "MeanValue": "mean", "StdValue": "std"}


def run_summary(df: pd.DataFrame, numerical: list[str], categorical: list[str]) -> dict:
    """Single-dataset data quality summary (no reference required)."""
    snapshot = _run(Report([DataSummaryPreset()]), _dataset(df, numerical, categorical), None)
    d = snapshot.dict()
    dataset, per_column = {}, {}
    for m in d["metrics"]:
        mtype, cfg, value = _metric_type(m), m["config"], m["value"]
        if mtype in DATASET_METRICS and "column_type" not in cfg:
            dataset[DATASET_METRICS[mtype]] = int(value)
        elif mtype == "DatasetMissingValueCount":
            dataset["missing_values"] = int(value["count"])
            dataset["missing_share"] = float(value["share"])
        elif mtype in COLUMN_METRICS and "column" in cfg:
            v = value["share"] if isinstance(value, dict) else value
            per_column.setdefault(cfg["column"], {})[COLUMN_METRICS[mtype]] = v
    columns = pd.DataFrame.from_dict(per_column, orient="index").rename_axis("column").reset_index()
    return {"dataset": dataset, "columns": columns, "html": snapshot.get_html_str(as_iframe=False)}


def run_classification(df: pd.DataFrame, target: str, prediction: str) -> dict:
    """Multiclass quality from labels only (scores are not passed as probabilities)."""
    ds = _dataset(
        df,
        [],
        [target, prediction],
        classification=[MulticlassClassification(target=target, prediction_labels=prediction)],
    )
    snapshot = _run(Report([ClassificationPreset()]), ds, None)
    d = snapshot.dict()
    headline, by_label = {}, {}
    for m in d["metrics"]:
        mtype = _metric_type(m)
        if mtype in ("Accuracy", "Precision", "Recall", "F1Score"):
            headline[mtype] = float(m["value"])
        elif mtype in ("PrecisionByLabel", "RecallByLabel", "F1ByLabel"):
            by_label[mtype.replace("ByLabel", "")] = m["value"]
    per_label = pd.DataFrame(by_label).rename_axis("label").reset_index() if by_label else pd.DataFrame()
    return {"headline": headline, "per_label": per_label, "html": snapshot.get_html_str(as_iframe=False)}
