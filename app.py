"""Evidently-based ML monitoring dashboard. Run with: streamlit run app.py"""
from __future__ import annotations

import io
import json
from pathlib import Path

import evidently
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from monitoring import alerts as alert_rules
from monitoring import evidently_reports as er
from monitoring import loader, quality, ui

APP_DIR = Path(__file__).parent
DERIVED = ["predicted_label", "predicted_level", "expected_level_truncated"]
NUM_METHODS = ["auto", "ks", "wasserstein", "psi", "jensenshannon", "kl_div", "anderson", "cramer_von_mises", "mannw", "t_test", "hellinger"]
CAT_METHODS = ["auto", "chisquare", "z", "jensenshannon", "psi", "kl_div", "TVD", "g_test", "fisher_exact", "hellinger"]

st.set_page_config(page_title="ML Monitoring Dashboard", page_icon=":material/monitoring:", layout="wide")
ui.inject_css()


# =========================================================================== cached work
@st.cache_data(show_spinner=False)
def load_path(path: str) -> pd.DataFrame:
    return loader.read_records(path)


@st.cache_data(show_spinner=False)
def load_upload(data: bytes, name: str) -> pd.DataFrame:
    return loader.read_records(io.BytesIO(data), name)


cached_drift = st.cache_data(show_spinner=False)(er.run_drift)
cached_summary = st.cache_data(show_spinner=False)(er.run_summary)
cached_classification = st.cache_data(show_spinner=False)(er.run_classification)


def pick_source(label: str, files: list[Path], hint: str, key: str):
    names = [f.name for f in files]
    if names:
        default = next((i for i, n in enumerate(names) if hint in n.lower()), 0)
        choice = st.sidebar.selectbox(f"{label} file", names, index=default, key=f"sel_{key}")
    upload = st.sidebar.file_uploader(
        f"…or upload {label.lower()}", type=[s.lstrip(".") for s in loader.SUPPORTED_SUFFIXES], key=f"up_{key}"
    )
    if upload is not None:
        return load_upload(upload.getvalue(), upload.name), upload.name
    if not names:
        return None, None
    return load_path(str(APP_DIR / choice)), choice


def usable_drift_columns(cols, ref, cur, split_col):
    usable, skipped = [], {}
    for c in cols:
        if c == split_col:
            skipped[c] = "split column used to build reference/current"
        elif c not in ref.columns or c not in cur.columns:
            skipped[c] = "missing from reference or current"
        elif ref[c].nunique() <= 1 and cur[c].nunique() <= 1 and set(ref[c].astype(str)) == set(cur[c].astype(str)):
            skipped[c] = "single identical value in both windows"
        else:
            usable.append(c)
    return usable, skipped


def disjoint_columns(cols, ref, cur):
    return [c for c in cols if set(ref[c].astype(str)).isdisjoint(set(cur[c].astype(str)))]


# =========================================================================== sidebar: data
st.sidebar.markdown("## Model Monitor")
st.sidebar.caption("Local Evidently monitoring · no cloud services")
st.sidebar.markdown("### Data sources")
files = loader.discover_files(APP_DIR)
pred_raw, pred_name = pick_source("Predictions", files, "pred", "pred")
act_raw, act_name = pick_source("Actuals", files, "actual", "act")
if pred_raw is None or act_raw is None:
    st.error("Provide both a predictions file and an actuals file (.jsonl, .json or .csv) in the app folder or via upload.")
    st.stop()

score_col = loader.find_score_column(pred_raw)
if score_col is None:
    st.error("The predictions file has no per-class score column (a list of {class, score} objects). Cannot continue.")
    st.stop()
pred_flat, info = loader.flatten_scores(pred_raw, score_col)
structure = loader.score_structure(pred_flat[info.score_columns].to_numpy())

keys = loader.find_join_keys(pred_flat, act_raw)
if not keys:
    st.error("Predictions and actuals share no column, so records cannot be matched.")
    st.stop()
key = st.sidebar.selectbox("Join key", keys, help="Columns present in both files; unique-in-both ID columns are listed first.")
act_cols = loader.find_actual_columns(act_raw, key, info.class_names)
label_col = act_cols["label"]

# =========================================================================== sidebar: interpretation
st.sidebar.markdown("### Prediction interpretation")
parts = loader.level_parts(info.class_names)
looks_cumulative = parts is not None and structure["share_non_increasing"] > 0.99 and structure["share_rows_sum_to_one"] < 0.5
mode_labels = {"exceedance": "Exceedance: score_k = P(level ≥ k)", "argmax": "Argmax: highest-scoring class"}
mode_options = ["exceedance", "argmax"] if parts else ["argmax"]
mode = st.sidebar.radio(
    "Decision rule for predicted label",
    mode_options,
    index=0 if (looks_cumulative or not parts) else 1,
    format_func=mode_labels.get,
    help="The file stores scores only. The default is chosen from the observed score structure (see Schema tab).",
)
threshold = st.sidebar.slider(
    "Exceedance threshold",
    0.05,
    0.95,
    0.5,
    0.05,
    disabled=mode != "exceedance",
    help="Predicted level = highest k with score ≥ threshold (0 if none). 0.5 corresponds to the predicted median.",
)
pred = loader.derive_predictions(pred_flat, info, mode, threshold)
schema = loader.infer_schema(pred, exclude=[key] + info.score_columns + DERIVED)
date_col = next((c for c in schema.datetime_columns if pred[c].astype(str).str.len().max() == 10), None)
ts_col = next((c for c in schema.datetime_columns if c != date_col), None)
ts_col = ts_col or next((c for c in schema.constant if "time" in c.lower()), None)

# =========================================================================== sidebar: baseline
st.sidebar.markdown("### Drift baseline")
baseline = st.sidebar.radio(
    "Reference data",
    ["split", "upload"],
    format_func={"split": "Split the predictions file", "upload": "Upload reference predictions"}.get,
    help="Actuals are never used as the drift reference.",
)
reference = current = None
split_col = None
baseline_desc = "no reference selected"
if baseline == "split":
    candidates = [c for c in schema.features + schema.datetime_columns if 2 <= pred[c].nunique() <= 12]
    if candidates:
        default = next((i for i, c in enumerate(candidates) if "horizon" in c.lower()), 0)
        split_col = st.sidebar.selectbox("Split column", candidates, index=default)
        values = sorted(pred[split_col].dropna().unique().tolist(), key=str)
        ref_val = st.sidebar.selectbox("Reference value", values, index=0)
        cur_val = st.sidebar.selectbox("Current value", values, index=len(values) - 1)
        reference, current = pred[pred[split_col] == ref_val], pred[pred[split_col] == cur_val]
        baseline_desc = f"`{split_col}` = {ref_val} ({len(reference)} rows) → `{split_col}` = {cur_val} ({len(current)} rows)"
        if ref_val == cur_val:
            st.sidebar.warning("Reference and current are the same slice.")
    else:
        st.sidebar.warning("No low-cardinality column available to split on.")
else:
    ref_upload = st.sidebar.file_uploader("Reference predictions file", type=[s.lstrip(".") for s in loader.SUPPORTED_SUFFIXES])
    if ref_upload is not None:
        ref_raw = load_upload(ref_upload.getvalue(), ref_upload.name)
        ref_score_col = loader.find_score_column(ref_raw)
        if ref_score_col is None:
            st.sidebar.error("Reference file has no score column.")
        else:
            ref_flat, ref_info = loader.flatten_scores(ref_raw, ref_score_col)
            if ref_info.class_names != info.class_names:
                st.sidebar.error("Reference classes differ from current predictions.")
            else:
                reference, current = loader.derive_predictions(ref_flat, ref_info, mode, threshold), pred
                baseline_desc = f"`{ref_upload.name}` ({len(reference)} rows) → `{pred_name}` ({len(current)} rows)"

st.sidebar.markdown("### Drift settings")
drift_share = st.sidebar.slider("Dataset drift when share of drifted columns ≥", 0.1, 1.0, 0.5, 0.05)
num_method = st.sidebar.selectbox("Numerical stat test", NUM_METHODS, help="'auto' lets Evidently choose per column.")
cat_method = st.sidebar.selectbox("Categorical stat test", CAT_METHODS)
num_method = None if num_method == "auto" else num_method
cat_method = None if cat_method == "auto" else cat_method

with st.sidebar.expander("Alert thresholds"):
    thresholds = {
        "min_match_rate": st.slider("Min. actuals match rate", 0.0, 1.0, 0.9, 0.05),
        "min_accuracy": st.slider("Min. accuracy", 0.0, 1.0, 0.7, 0.05),
        "min_f1": st.slider("Min. macro F1", 0.0, 1.0, 0.6, 0.05),
    }

# =========================================================================== computations
with st.spinner("Running Evidently reports…"):
    data_drift = pred_drift = None
    feat_skipped, pred_skipped, by_construction = {}, {}, []
    if reference is not None and len(reference) and len(current):
        f_num, s1 = usable_drift_columns(schema.numerical, reference, current, split_col)
        f_cat, s2 = usable_drift_columns(schema.categorical, reference, current, split_col)
        feat_skipped = {**s1, **s2, **{c: "constant across the whole file" for c in schema.constant}}
        feat_skipped.update({c: "date/time column (not a model input feature)" for c in schema.datetime_columns})
        feat_skipped.update({c: "identifier" for c in schema.id_columns + [key]})
        by_construction = disjoint_columns(f_num + f_cat, reference, current)
        if f_num or f_cat:
            cols = f_num + f_cat
            data_drift = cached_drift(reference[cols], current[cols], f_num, f_cat, drift_share, num_method, cat_method)

        p_num_all = info.score_columns + [c for c in ["expected_level_truncated"] if c in pred.columns]
        p_num, pred_skipped = usable_drift_columns(p_num_all, reference, current, None)
        p_cat, s3 = usable_drift_columns(["predicted_label"], reference, current, None)
        pred_skipped.update(s3)
        if p_num or p_cat:
            cols = p_num + p_cat
            pred_drift = cached_drift(reference[cols], current[cols], p_num, p_cat, drift_share, num_method, cat_method)

    diag = loader.join_diagnostics(pred, act_raw, key, date_col)
    joined = loader.join_records(pred, act_raw, key)
    target = None
    if label_col:
        target = f"{label_col}_actual" if label_col in pred.columns else label_col
    performance, cm_labels, cm = None, [], None
    if len(joined) and target:
        frame = joined[[target, "predicted_label"]].astype(str)
        performance = cached_classification(frame, target, "predicted_label")
        cm_labels = sorted(set(frame[target]) | set(frame["predicted_label"]), key=loader._level_sort_key)
        cm = confusion_matrix(frame[target], frame["predicted_label"], labels=cm_labels)

    pred_summary = cached_summary(pred, schema.numerical + info.score_columns, schema.categorical)
    act_summary = cached_summary(act_raw, act_cols["numeric"], [label_col] if label_col else [])
    pred_checks = quality.prediction_checks(pred, key, info)
    act_checks = quality.actual_checks(act_raw, key, label_col, act_cols["numeric"])

alerts = alert_rules.evaluate(
    diag, performance, data_drift, pred_drift, by_construction,
    {"predictions": pred_checks, "actuals": act_checks}, thresholds,
)
alerts_df = alert_rules.to_frame(alerts)

# =========================================================================== limitations
def fmt_range(counts: pd.Series) -> str:
    return f"{counts.index.min()} → {counts.index.max()}" if len(counts) else "unknown"


limitations = []
if diag["matched"] == 0:
    limitations.append(
        f"**No prediction matches an actual on `{key}`.** Predictions cover {fmt_range(diag['prediction_dates'])}; "
        f"actuals cover {fmt_range(diag['actual_dates'])} ({diag['actual_date_source'] or 'no dates found'}). "
        "Accuracy, precision, recall, F1 and the confusion matrix therefore cannot be computed."
    )
if ts_col and pred[ts_col].nunique() == 1:
    limitations.append(
        f"All predictions come from a single scoring batch (`{ts_col}` = {pred[ts_col].iloc[0]}), so drift over time "
        "cannot be observed within this file."
    )
if baseline == "split":
    limitations.append(
        "No training or historical reference dataset was provided. Drift compares two slices of the same prediction "
        f"batch ({baseline_desc}); it shows how those slices differ, not drift from training. Upload a reference "
        "predictions file in the sidebar for a true baseline."
    )
if mode == "exceedance":
    limitations.append(
        f"The predictions file stores scores only, with no predicted label. Scores are non-increasing across levels in "
        f"{structure['share_non_increasing']:.0%} of rows and sum to 1 in only {structure['share_rows_sum_to_one']:.0%} of rows "
        f"(row sums {structure['row_sum_min']:.3f}–{structure['row_sum_max']:.2f}), which fits P(level ≥ k) rather than "
        f"exclusive class probabilities. Predicted labels are derived as the highest level with score ≥ {threshold:.2f} "
        "(level 0 if none). This is an interpretation, not a stored value."
    )
if label_col:
    unscored = sorted(set(act_raw[label_col].astype(str)) - set(info.class_names), key=loader._level_sort_key)
    if unscored:
        limitations.append(
            f"Actual labels include classes that have no score in the predictions: {', '.join(f'`{u}`' for u in unscored)}."
            + (" Argmax can never predict them." if mode == "argmax" else "")
        )
capped = act_checks[act_checks["detail"].str.contains("capped", na=False)]
for _, row in capped.iterrows():
    limitations.append(f"Actual labels are capped: {row['detail']}")

# =========================================================================== header & KPIs
worst = alerts_df["severity"].iloc[0] if len(alerts_df) else "OK"
batch = f" · batch `{pred[ts_col].iloc[0]}`" if ts_col and pred[ts_col].nunique() == 1 else ""
ui.header(
    "Model Monitoring Dashboard",
    ui.md_code(f"Predictions `{pred_name}` · {len(pred):,} rows{batch}  |  Actuals `{act_name}` · {len(act_raw):,} rows"),
    [(f"Status: {worst}", worst), (f"Evidently {evidently.__version__}", "INFO")],
)


def drift_card(result, label):
    if result is None:
        return {"label": label, "value": "N/A", "sub": "no reference", "tone": "muted"}
    t = result["table"]
    drifted = t[t["drift_detected"]]
    unexpected = drifted[~drifted["column"].isin(by_construction)]
    tone = "warn" if len(unexpected) else ("good" if drifted.empty else "neutral")
    sub = f"{len(drifted) - len(unexpected)} by construction" if len(drifted) - len(unexpected) else "columns drifted"
    return {"label": label, "value": f"{len(drifted)} / {len(t)}", "sub": sub, "tone": tone}


n_open = int(alerts_df["severity"].isin(["CRITICAL", "WARNING"]).sum())
acc = performance["headline"].get("Accuracy") if performance else None
ui.kpi_row(
    [
        {"label": "Predictions", "value": f"{len(pred):,}", "sub": fmt_range(diag["prediction_dates"]), "tone": "neutral"},
        {"label": "Actuals", "value": f"{len(act_raw):,}", "sub": fmt_range(diag["actual_dates"]), "tone": "neutral"},
        {
            "label": "Matched records",
            "value": f"{diag['matched']:,}",
            "sub": f"{diag['prediction_match_rate']:.1%} of predictions",
            "tone": "bad" if diag["matched"] == 0 else ("good" if diag["prediction_match_rate"] >= thresholds["min_match_rate"] else "warn"),
        },
        {
            "label": "Accuracy",
            "value": f"{acc:.1%}" if acc is not None else "N/A",
            "sub": "Evidently" if acc is not None else "no matched actuals",
            "tone": "muted" if acc is None else ("good" if acc >= thresholds["min_accuracy"] else "warn"),
        },
        drift_card(data_drift, "Feature drift"),
        drift_card(pred_drift, "Prediction drift"),
        {
            "label": "Open alerts",
            "value": str(n_open),
            "sub": f"{int((alerts_df['severity'] == 'CRITICAL').sum())} critical",
            "tone": "bad" if (alerts_df["severity"] == "CRITICAL").any() else ("warn" if n_open else "good"),
        },
    ]
)

tabs = st.tabs(["Overview", "Performance", "Data Drift", "Prediction Drift", "Data Quality", "Monitors & Alerts", "Schema"])


# =========================================================================== helpers for charts
def distribution_fig(col: str, ref: pd.DataFrame, cur: pd.DataFrame, numerical: bool):
    if numerical:
        fig = go.Figure()
        fig.add_histogram(x=ref[col], name="reference", histnorm="probability", marker_color=ui.REFERENCE, opacity=0.75, nbinsx=40)
        fig.add_histogram(x=cur[col], name="current", histnorm="probability", marker_color=ui.CURRENT, opacity=0.6, nbinsx=40)
        fig.update_layout(barmode="overlay", title=f"Distribution of {col}", yaxis_title="share of rows")
    else:
        shares = pd.concat(
            [
                ref[col].astype(str).value_counts(normalize=True).rename("share").to_frame().assign(window="reference"),
                cur[col].astype(str).value_counts(normalize=True).rename("share").to_frame().assign(window="current"),
            ]
        ).rename_axis(col).reset_index()
        order = sorted(shares[col].unique(), key=loader._level_sort_key)
        fig = px.bar(
            shares, x=col, y="share", color="window", barmode="group", title=f"Distribution of {col}",
            category_orders={col: order}, color_discrete_map={"reference": ui.REFERENCE, "current": ui.CURRENT},
        )
    return ui.style_fig(fig)


def render_drift(result, ref, cur, skipped, key_prefix, file_name):
    if result is None:
        st.info("Select a reference in the sidebar (split the predictions file or upload a reference file) to run drift detection.")
        return
    ui.note(ui.md_code(f"Reference → current: {baseline_desc}. Detection by Evidently `DataDriftPreset`."))
    t = result["table"].copy()
    s = result["summary"]
    t["by_construction"] = t["column"].isin(by_construction)
    ui.kpi_row(
        [
            {"label": "Columns tested", "value": str(len(t)), "tone": "neutral"},
            {"label": "Drifted columns", "value": str(int(t["drift_detected"].sum())), "tone": "warn" if t["drift_detected"].any() else "good"},
            {"label": "Drifted share", "value": f"{s['drifted_share']:.0%}", "sub": f"threshold {s['drift_share_threshold']:.0%}", "tone": "neutral"},
            {"label": "Dataset drift", "value": "Yes" if s["dataset_drift"] else "No", "tone": "warn" if s["dataset_drift"] else "good"},
        ]
    )
    t["status"] = np.where(t["drift_detected"], np.where(t["by_construction"], "INFO", "FAIL"), "PASS")
    fig = px.scatter(
        t.sort_values("drift_score"), x="drift_score", y="column",
        color="status", color_discrete_map={"PASS": "#12B76A", "FAIL": "#F04438", "INFO": "#6172F3"},
        hover_data=["method", "threshold", "type"], title="Drift score per column",
    )
    fig.update_traces(marker=dict(size=13, line=dict(width=1, color="white")))
    fig.update_layout(yaxis_title=None, xaxis_range=[-0.05, max(1.05, float(t["drift_score"].max()) * 1.1)])
    c1, c2 = st.columns([1, 1])
    c1.plotly_chart(ui.style_fig(fig, height=max(300, 26 * len(t) + 80)), width="stretch")
    c1.caption("For p-value tests a lower score means stronger drift; for distance tests a higher score does. "
               "Pass/fail comes from Evidently's per-column drift test. INFO = drifted, but values do not overlap by construction.")
    with c2:
        st.dataframe(
            t[["column", "type", "method", "threshold", "drift_score", "status", "by_construction"]]
            .style.map(ui.status_style, subset=["status"]).format({"drift_score": "{:.4g}", "threshold": "{:.3g}"}),
            hide_index=True, width="stretch", height=min(420, 36 * len(t) + 40),
        )
        col = st.selectbox("Inspect column", t["column"].tolist(), key=f"{key_prefix}_col")
        is_num = t.loc[t["column"] == col, "type"].iloc[0] == "numerical"
    st.plotly_chart(distribution_fig(col, ref, cur, is_num), width="stretch")
    if skipped:
        with st.expander(f"Columns not tested ({len(skipped)})"):
            st.dataframe(pd.DataFrame(skipped.items(), columns=["column", "reason"]), hide_index=True, width="stretch")
    ui.evidently_report(result["html"], key_prefix, file_name)


# =========================================================================== Overview
with tabs[0]:
    if limitations:
        with st.container(border=True):
            st.markdown("#### Data limitations")
            st.markdown("\n".join(f"- {l}" for l in limitations))

    c1, c2 = st.columns(2)
    cov = pd.concat(
        [
            diag["prediction_dates"].rename("records").to_frame().assign(dataset="predictions"),
            diag["actual_dates"].rename("records").to_frame().assign(dataset="actuals"),
        ]
    ).rename_axis("date").reset_index()
    if len(cov):
        fig = px.bar(cov, x="date", y="records", color="dataset", title="Record coverage by date",
                     color_discrete_map={"predictions": ui.CURRENT, "actuals": ui.ACTUAL})
        c1.plotly_chart(ui.style_fig(fig), width="stretch")
        c1.caption("Prediction dates come from the `{}` column; actual dates are {}.".format(
            date_col or key, diag["actual_date_source"] or "unavailable"))

    group = split_col if split_col else None
    dist = pred.groupby([group, "predicted_label"] if group else ["predicted_label"]).size().rename("rows").reset_index()
    if group:
        dist["slice"] = f"{group}=" + dist[group].astype(str)
    order = sorted(dist["predicted_label"].unique(), key=loader._level_sort_key)
    fig = px.bar(dist, x="predicted_label", y="rows", color="slice" if group else None, barmode="group",
                 category_orders={"predicted_label": order}, title="Predicted label distribution (derived)",
                 color_discrete_sequence=[ui.REFERENCE, ui.CURRENT, "#9E77ED", "#53B1FD"])
    c2.plotly_chart(ui.style_fig(fig), width="stretch")

    c3, c4 = st.columns(2)
    if label_col:
        adist = act_raw[label_col].astype(str).value_counts().rename("rows").rename_axis(label_col).reset_index()
        fig = px.bar(adist, x=label_col, y="rows", title=f"Actual label distribution ({fmt_range(diag['actual_dates'])})",
                     category_orders={label_col: sorted(adist[label_col], key=loader._level_sort_key)},
                     color_discrete_sequence=[ui.ACTUAL])
        c3.plotly_chart(ui.style_fig(fig), width="stretch")
        c3.caption("Actuals are shown for monitoring only; they cover a different period and are not used as a drift reference.")
    with c4:
        st.markdown("##### Monitor status")
        status = (
            alerts_df.assign(rank=alerts_df["severity"].map(alert_rules.SEVERITY_ORDER))
            .sort_values("rank").groupby("monitor", sort=False).first().reset_index()[["monitor", "severity", "title"]]
        )
        st.dataframe(status.style.map(ui.status_style, subset=["severity"]), hide_index=True, width="stretch")

# =========================================================================== Performance
with tabs[1]:
    if performance is None:
        st.error(
            "Performance metrics are unavailable: no prediction could be matched to an actual label"
            + ("" if label_col else " (no label column found in the actuals file)") + "."
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Join diagnostics")
            rows = [
                ("Join key", key),
                ("Predictions", f"{diag['n_predictions']:,}"),
                ("Actuals", f"{diag['n_actuals']:,}"),
                ("Matched records", f"{diag['matched']:,}"),
                ("Duplicate prediction keys", diag["duplicate_prediction_keys"]),
                ("Duplicate actual keys", diag["duplicate_actual_keys"]),
                ("Prediction date range", fmt_range(diag["prediction_dates"])),
                ("Actual date range", fmt_range(diag["actual_dates"])),
                ("Overlapping dates", ", ".join(map(str, diag["date_overlap"])) or "none"),
            ]
            if "undated_key_overlap_pred" in diag:
                rows.append(("Prediction keys whose non-date part exists in actuals", f"{diag['undated_key_overlap_pred']:.0%}"))
                rows.append(("Actual keys whose non-date part exists in predictions", f"{diag['undated_key_overlap_actual']:.0%}"))
            st.dataframe(pd.DataFrame(rows, columns=["item", "value"]).astype(str), hide_index=True, width="stretch")
        with c2:
            st.markdown("##### What is needed")
            needed = ", ".join(map(str, diag["prediction_dates"].index)) or "the predicted dates"
            st.markdown(
                f"- Actuals whose `{key}` values match the predictions, i.e. outcomes for **{needed}**.\n"
                "- Once such a file is loaded (sidebar → upload actuals), this tab shows Evidently accuracy, macro "
                "precision, recall and F1, per-label metrics and a confusion matrix.\n"
                "- When the ID format matches apart from the date, the records describe the same segments but "
                "different days. The two files cannot be paired without inventing outcomes."
            )
            sample = pd.DataFrame({"prediction keys (sample)": pred[key].head(5).values, "actual keys (sample)": act_raw[key].head(5).values})
            st.dataframe(sample, hide_index=True, width="stretch")
    else:
        h = performance["headline"]
        ui.kpi_row(
            [
                {"label": "Matched records", "value": f"{len(joined):,}", "sub": f"{diag['prediction_match_rate']:.1%} of predictions"},
                {"label": "Accuracy", "value": f"{h['Accuracy']:.3f}"},
                {"label": "Precision (macro)", "value": f"{h['Precision']:.3f}"},
                {"label": "Recall (macro)", "value": f"{h['Recall']:.3f}"},
                {"label": "F1 (macro)", "value": f"{h['F1Score']:.3f}"},
            ]
        )
        c1, c2 = st.columns([1.2, 1])
        fig = px.imshow(cm, x=cm_labels, y=cm_labels, text_auto=True, color_continuous_scale="Purples",
                        labels=dict(x="Predicted", y="Actual", color="rows"), title="Confusion matrix")
        c1.plotly_chart(ui.style_fig(fig, height=520), width="stretch")
        with c2:
            st.markdown("##### Per-label metrics (Evidently)")
            support = joined[target].astype(str).value_counts().rename("support")
            per_label = performance["per_label"].merge(support, left_on="label", right_index=True, how="left")
            st.dataframe(per_label.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}), hide_index=True, width="stretch")
        ui.evidently_report(performance["html"], "perf", "evidently_classification_report.html")

# =========================================================================== Drift tabs
with tabs[2]:
    st.markdown("#### Feature (input data) drift")
    render_drift(data_drift, reference, current, feat_skipped, "data_drift", "evidently_data_drift_report.html")

with tabs[3]:
    st.markdown("#### Prediction drift")
    st.caption("Raw per-class scores, the derived predicted label and the sum of scores (expected level, truncated at the top level).")
    render_drift(pred_drift, reference, current, pred_skipped, "pred_drift", "evidently_prediction_drift_report.html")
    if pred_drift is not None:
        c1, c2 = st.columns(2)
        mean_scores = pd.DataFrame(
            {"class": info.class_names, "reference": reference[info.score_columns].mean().values,
             "current": current[info.score_columns].mean().values}
        ).melt(id_vars="class", var_name="window", value_name="mean score")
        fig = px.line(mean_scores, x="class", y="mean score", color="window", markers=True, title="Mean score per class",
                      color_discrete_map={"reference": ui.REFERENCE, "current": ui.CURRENT})
        c1.plotly_chart(ui.style_fig(fig), width="stretch")
        seg_options = [c for c in schema.categorical if c != split_col]
        if seg_options and "predicted_level" in pred.columns:
            seg = c2.selectbox("Segment by", seg_options, key="seg_col")
            seg_df = pd.concat(
                [reference.assign(window="reference"), current.assign(window="current")]
            ).groupby(["window", seg])["predicted_level"].mean().rename("mean predicted level").reset_index()
            fig = px.bar(seg_df, x=seg, y="mean predicted level", color="window", barmode="group",
                         title=f"Mean predicted level by {seg}",
                         color_discrete_map={"reference": ui.REFERENCE, "current": ui.CURRENT})
            c2.plotly_chart(ui.style_fig(fig), width="stretch")

# =========================================================================== Data quality
with tabs[4]:
    for title, summary, checks, file_name, k in (
        (f"Predictions · {pred_name}", pred_summary, pred_checks, "evidently_predictions_quality.html", "q_pred"),
        (f"Actuals · {act_name}", act_summary, act_checks, "evidently_actuals_quality.html", "q_act"),
    ):
        with st.container(border=True):
            st.markdown(f"#### {title}")
            ds = summary["dataset"]
            ui.kpi_row(
                [
                    {"label": "Rows", "value": f"{ds.get('rows', 0):,}"},
                    {"label": "Columns analysed", "value": str(ds.get("columns", 0))},
                    {"label": "Missing values", "value": f"{ds.get('missing_values', 0):,}", "tone": "bad" if ds.get("missing_values") else "good"},
                    {"label": "Duplicated rows", "value": str(ds.get("duplicated_rows", 0)), "tone": "warn" if ds.get("duplicated_rows") else "good"},
                    {"label": "Constant columns", "value": str(ds.get("constant_columns", 0)), "tone": "muted"},
                ]
            )
            c1, c2 = st.columns([1.3, 1])
            with c1:
                st.markdown("##### Integrity checks")
                st.dataframe(checks.style.map(ui.status_style, subset=["status"]), hide_index=True, width="stretch")
            with c2:
                st.markdown("##### Column statistics (Evidently)")
                st.dataframe(summary["columns"], hide_index=True, width="stretch", height=300)
            ui.evidently_report(summary["html"], k, file_name)
    if schema.constant:
        st.caption("Columns constant across the predictions file (excluded from drift): " + ", ".join(f"`{c}`" for c in schema.constant))

# =========================================================================== Alerts
with tabs[5]:
    counts = alerts_df["severity"].value_counts()
    ui.kpi_row(
        [
            {"label": sev.title(), "value": str(int(counts.get(sev, 0))), "tone": tone}
            for sev, tone in (("CRITICAL", "bad"), ("WARNING", "warn"), ("INFO", "neutral"), ("OK", "good"))
        ]
    )
    sev_filter = st.multiselect("Severity", list(alert_rules.SEVERITY_ORDER), default=["CRITICAL", "WARNING", "INFO", "OK"])
    for a in alerts:
        if a.severity in sev_filter:
            ui.alert_card(a.severity, a.monitor, a.title, a.detail)
    c1, c2 = st.columns(2)
    c1.download_button("Download alerts (CSV)", alerts_df.to_csv(index=False), "monitoring_alerts.csv", "text/csv")
    c2.download_button("Download alerts (JSON)", json.dumps(alerts_df.to_dict("records"), indent=2), "monitoring_alerts.json", "application/json")
    st.caption(
        f"Rules: match rate ≥ {thresholds['min_match_rate']:.0%}, accuracy ≥ {thresholds['min_accuracy']:.2f}, "
        f"macro F1 ≥ {thresholds['min_f1']:.2f}, any failed Evidently drift test, any failed integrity check."
    )

# =========================================================================== Schema
with tabs[6]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"##### Predictions · `{pred_name}`")
        st.dataframe(loader.profile_columns(pred_raw), hide_index=True, width="stretch")
    with c2:
        st.markdown(f"##### Actuals · `{act_name}`")
        st.dataframe(loader.profile_columns(act_raw), hide_index=True, width="stretch")
    roles = pd.DataFrame(
        [
            ("Join key", key),
            ("Other identifiers", ", ".join(c for c in schema.id_columns if c != key) or "-"),
            ("Date / time columns", ", ".join(schema.datetime_columns) or "-"),
            ("Numerical features", ", ".join(schema.numerical) or "-"),
            ("Categorical features", ", ".join(schema.categorical) or "-"),
            ("Constant columns", ", ".join(schema.constant) or "-"),
            ("Score column", f"{info.source_column} → {len(info.class_names)} columns ({info.class_key}/{info.score_key})"),
            ("Classes", ", ".join(info.class_names)),
            ("Actual label column", label_col or "not found"),
            ("Actual numeric columns", ", ".join(act_cols["numeric"]) or "-"),
        ],
        columns=["role", "columns"],
    )
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("##### Inferred roles")
        st.dataframe(roles, hide_index=True, width="stretch")
    with c4:
        st.markdown("##### Score structure")
        st.dataframe(pd.DataFrame(structure.items(), columns=["property", "value"]).astype(str), hide_index=True, width="stretch")
