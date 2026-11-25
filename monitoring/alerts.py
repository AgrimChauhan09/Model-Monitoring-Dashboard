"""Rule-based monitors that turn computed results into alerts."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

SEVERITY_ORDER = {"CRITICAL": 0, "WARNING": 1, "INFO": 2, "OK": 3}


@dataclass
class Alert:
    severity: str
    monitor: str
    title: str
    detail: str


def evaluate(
    join: dict,
    performance: dict | None,
    data_drift: dict | None,
    prediction_drift: dict | None,
    by_construction: list[str],
    quality_tables: dict[str, pd.DataFrame],
    thresholds: dict,
) -> list[Alert]:
    alerts: list[Alert] = []

    rate = join["prediction_match_rate"]
    if join["matched"] == 0:
        alerts.append(
            Alert(
                "CRITICAL",
                "Actuals join",
                "No predictions could be matched to actuals",
                f"0 of {join['n_predictions']} predictions share a `{join['key']}` with the "
                f"{join['n_actuals']} actuals. Performance metrics cannot be computed.",
            )
        )
    elif rate < thresholds["min_match_rate"]:
        alerts.append(
            Alert("WARNING", "Actuals join", "Low actuals coverage", f"Only {rate:.1%} of predictions have actuals.")
        )
    else:
        alerts.append(Alert("OK", "Actuals join", "Actuals coverage healthy", f"{rate:.1%} of predictions matched."))

    if performance:
        h = performance["headline"]
        for metric, limit_key in (("Accuracy", "min_accuracy"), ("F1Score", "min_f1")):
            value, limit = h.get(metric), thresholds[limit_key]
            if value is None:
                continue
            ok = value >= limit
            alerts.append(
                Alert(
                    "OK" if ok else "WARNING",
                    "Performance",
                    f"{metric} {'above' if ok else 'below'} threshold",
                    f"{metric} = {value:.3f} (threshold {limit:.2f}).",
                )
            )

    for name, result in (("Data drift", data_drift), ("Prediction drift", prediction_drift)):
        if not result or result["table"].empty:
            continue
        table, summary = result["table"], result["summary"]
        drifted = table[table["drift_detected"]]
        expected = drifted[drifted["column"].isin(by_construction)]
        unexpected = drifted[~drifted["column"].isin(by_construction)]
        if not unexpected.empty:
            alerts.append(
                Alert(
                    "WARNING",
                    name,
                    f"{len(unexpected)} column(s) drifted",
                    "Drift detected in: " + ", ".join(f"`{c}`" for c in unexpected["column"]),
                )
            )
        if not expected.empty:
            alerts.append(
                Alert(
                    "INFO",
                    name,
                    f"{len(expected)} column(s) differ by construction",
                    "These columns have no overlapping values between reference and current, which is expected "
                    "for the chosen split: " + ", ".join(f"`{c}`" for c in expected["column"]),
                )
            )
        if summary.get("dataset_drift"):
            alerts.append(
                Alert(
                    "WARNING",
                    name,
                    "Dataset-level drift",
                    f"{summary['drifted_share']:.0%} of columns drifted (threshold {summary['drift_share_threshold']:.0%}).",
                )
            )
        if drifted.empty:
            alerts.append(Alert("OK", name, "No drift detected", f"{len(table)} columns tested."))

    for dataset, table in quality_tables.items():
        for _, row in table[table["status"] == "FAIL"].iterrows():
            alerts.append(Alert("WARNING", f"Data quality: {dataset}", row["check"], f"{row['value']} - {row['detail']}"))
        if not (table["status"] == "FAIL").any():
            alerts.append(Alert("OK", f"Data quality: {dataset}", "All integrity checks passed", f"{len(table)} checks run."))

    return sorted(alerts, key=lambda a: SEVERITY_ORDER[a.severity])


def to_frame(alerts: list[Alert]) -> pd.DataFrame:
    return pd.DataFrame([asdict(a) for a in alerts])
