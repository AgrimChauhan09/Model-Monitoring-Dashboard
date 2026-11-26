"""Thin wrappers around the Evidently 0.7.x API (Report / Dataset / DataDefinition).

Each function returns parsed values for the dashboard plus the rendered Evidently
HTML report so the native Evidently view can be embedded as well.
"""
from __future__ import annotations

import pandas as pd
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
    snapshot = report.run(
        _dataset(current, numerical, categorical),
        _dataset(reference, numerical, categorical),
    )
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


def value_drift_over_time(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    column: str,
    numerical: bool,
    ts_column: str,
    freq: str,
    method: str = "psi",
    max_buckets: int = 60,
) -> pd.DataFrame:
    """Drift score of one column per time bucket of `current` against the whole reference."""
    num, cat = ([column], []) if numerical else ([], [column])
    ref_ds = _dataset(reference, num, cat)
    rows = []
    for bucket, part in list(current.groupby(pd.Grouper(key=ts_column, freq=freq)))[-max_buckets:]:
        score = None
        if len(part):
            snap = Report([ValueDrift(column=column, method=method)]).run(_dataset(part, num, cat), ref_ds)
            score = float(snap.dict()["metrics"][0]["value"])
        rows.append({"bucket": bucket, "volume": len(part), "drift": score})
    return pd.DataFrame(rows)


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
    snapshot = Report([DataSummaryPreset()]).run(_dataset(df, numerical, categorical), None)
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
    snapshot = Report([ClassificationPreset()]).run(ds, None)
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
