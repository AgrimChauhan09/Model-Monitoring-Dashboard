import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix

from monitoring import evidently_reports as er
from monitoring import loader, quality, registry, theme
from monitoring import model_data as md
from monitoring import monitors

TABS = ["Performance", "Drift", "Embeddings", "Monitor", "Dashboard"]
SUBTABS = ["Table", "Embeddings Projector", "Slices", "More Charts (Confusion Matrix, etc)"]
DRIFT_METHODS = {"PSI": "psi", "JS Distance": "jensenshannon", "KL Divergence": "kl_div"}
cached_classification = st.cache_data(show_spinner=False)(er.run_classification)
cached_summary = st.cache_data(show_spinner=False)(er.run_summary)
cached_drift_over_time = st.cache_data(show_spinner=False)(er.value_drift_over_time)

model_id = st.query_params.get("id")
model = registry.get_model(model_id) if model_id else None
if model is None:
    theme.empty_state("Model not found", "Open a model from the ML Models page.")
    st.page_link("views/models.py", label="Back to ML Models", icon=":material/arrow_back:")
    st.stop()

data = md.load_model_data(model)
K = f"{model_id}_"
st.session_state.setdefault(K + "filters", [])


def label(col: str) -> str:
    return md.DISPLAY.get(col, col)


# =========================================================================== header
theme.breadcrumb([("ML Models", "models"), (model["name"], None)])
h1, h2 = st.columns([8, 1.2])
with h1:
    theme.title(model["name"], [f"ID  {model['id']}", model["type"]])
with h2.popover("Config", icon=":material/tune:", width="stretch"):
    st.markdown("**Model config**")
    rule = st.radio("Prediction label", ["argmax", "exceedance"],
                    index=["argmax", "exceedance"].index(model.get("prediction_label_rule", "argmax")),
                    format_func={"argmax": "Argmax (highest score)", "exceedance": "Exceedance: highest k with score ≥ threshold"}.get)
    thr = st.slider("Exceedance threshold", 0.05, 0.95, float(model.get("exceedance_threshold", 0.5)), 0.05,
                    disabled=rule != "exceedance")
    if st.button("Save config", type="primary"):
        registry.update_model(model_id, prediction_label_rule=rule, exceedance_threshold=thr)
        st.rerun()

for issue in data.issues:
    st.warning(issue)

default_tab = st.query_params.get("tab", "Performance")
with st.container(key="model_tabs"):
    tab = st.radio("Tab", TABS, index=TABS.index(default_tab) if default_tab in TABS else 0, horizontal=True,
                   label_visibility="collapsed", key=K + "tab")
st.query_params["tab"] = tab


# =========================================================================== shared toolbar pieces
def env_select(key: str) -> str:
    with st.container(key="env_select"):
        return st.selectbox("Environment", registry.ENVIRONMENTS, format_func=str.title, key=key,
                            label_visibility="collapsed")


def date_range(df: pd.DataFrame, key: str):
    extent = md.time_extent(df)
    end = extent[1].date() if extent else date.today()
    start = max(extent[0].date(), end - timedelta(days=6)) if extent else end - timedelta(days=6)
    start = min(start, end - timedelta(days=6))
    value = st.date_input("Time range", value=(start, end), format="MM/DD/YYYY", key=key, label_visibility="collapsed")
    if isinstance(value, (tuple, list)):
        return (value[0], value[1]) if len(value) == 2 else (value[0], value[0])
    return value, value


def filter_controls(df: pd.DataFrame):
    filters = st.session_state[K + "filters"]
    with st.popover("Filter by", icon=":material/filter_list:"):
        cols = data.features + [md.PRED, md.ACTUAL]
        col = st.selectbox("Dimension", cols, format_func=label, key=K + "f_col")
        op = st.radio("Operator", ["is", "is not"], horizontal=True, key=K + "f_op")
        options = sorted(df[col].dropna().astype(str).unique().tolist(), key=loader._level_sort_key)[:500] if col in df else []
        values = st.multiselect("Values", options, key=K + "f_vals")
        if st.button("Add filter", type="primary", disabled=not values):
            filters.append({"column": col, "op": op, "values": values})
            st.rerun()
    return filters


def filter_chips():
    filters = st.session_state[K + "filters"]
    if not filters:
        return
    chips = "".join(f'<span class="az-filter">{theme.esc(md.filter_label(f))}</span>' for f in filters)
    c1, c2 = st.columns([8, 1])
    c1.markdown(chips, unsafe_allow_html=True)
    if c2.button("Clear filters", type="tertiary", key=K + "clear"):
        st.session_state[K + "filters"] = []
        st.rerun()


def version_filter(df: pd.DataFrame, key: str) -> pd.DataFrame:
    version_col = next((c for c in df.columns if c.lower() in ("model_version", "version")), None)
    versions = sorted(df[version_col].dropna().astype(str).unique()) if version_col else []
    v = st.selectbox("Version", ["All versions"] + versions, key=key, label_visibility="collapsed",
                     format_func=lambda x: "Version  all versions" if x == "All versions" else f"Version  {x}")
    return df if v == "All versions" else df[df[version_col].astype(str) == v]


def fmt(v, metric: str = "") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "No data"
    if "Volume" in metric:
        return f"{v:,.0f}"
    return f"{v:.4f}"


# =========================================================================== Performance
def overtime_figure(series: list[tuple[str, pd.DataFrame, str]], metric: str, freq: str, start, end):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for name, ts, color in series:
        if ts.empty:
            continue
        fig.add_bar(x=ts["bucket"], y=ts["volume"], name=f"Traffic {name}", marker_color=color, opacity=0.18,
                    secondary_y=True)
        if ts["value"].notna().any():
            fig.add_scatter(x=ts["bucket"], y=ts["value"], name=f"{metric} {name}", mode="lines+markers",
                            line=dict(color=color, width=2, dash="dot"), marker=dict(size=5), secondary_y=False,
                            connectgaps=False)
    fig.update_yaxes(title_text=metric, secondary_y=False)
    fig.update_yaxes(title_text="Traffic", secondary_y=True, showgrid=False)
    fig.update_layout(barmode="overlay")
    return theme.time_axis(theme.style_fig(fig, height=260), start, end, freq)


def performance_tab():
    t1, t2, t3, _, t5 = st.columns([1.3, 1.6, 2, 3, 1.1])
    with t1:
        env = env_select(K + "perf_env")
    env_df = data.env(env)
    with t2:
        env_df = version_filter(env_df, K + "perf_version")
    with t3:
        start, end = date_range(env_df, K + f"perf_range_{env}")
    with t5.popover("Compare", icon=":material/compare_arrows:", width="stretch"):
        compare = st.toggle("Add comparison dataset (B)", key=K + "cmp_on")
        b_env = st.selectbox("Environment", registry.ENVIRONMENTS, format_func=str.title, key=K + "cmp_env")
        b_col = st.selectbox("Slice (optional)", ["(none)"] + data.features, key=K + "cmp_col")
        b_val = None
        if b_col != "(none)" and b_col in data.env(b_env):
            b_val = st.selectbox("Value", sorted(data.env(b_env)[b_col].astype(str).unique(), key=loader._level_sort_key),
                                 key=K + "cmp_val")

    m1, m2, m3, _ = st.columns([1.6, 1, 1.1, 5])
    perf_default = next((m for m in md.PERFORMANCE_METRICS if md.compute_metric(env_df, m) is not None), "Prediction Volume")
    metric = m1.selectbox("Metric", md.ALL_METRICS, index=md.ALL_METRICS.index(perf_default), key=K + "metric",
                          format_func=lambda m: f"Metric  {m}", label_visibility="collapsed")
    gran = m2.selectbox("Granularity", list(md.GRANULARITY), key=K + "gran", label_visibility="collapsed")
    with m3:
        filters = filter_controls(env_df)
    filter_chips()

    a = md.apply_filters(env_df, filters, start, end)
    b = None
    if compare:
        b_df = data.env(b_env)
        b = md.apply_filters(b_df, [{"column": b_col, "op": "is", "values": [b_val]}] if b_val is not None else [],
                             start if b_env == env else None, end if b_env == env else None)
    freq = md.resolve_freq(start, end, gran)

    with st.container(border=True):
        c1, c2 = st.columns([6, 1])
        c1.markdown("**Primary Dataset**")
        if env_df.empty:
            c1.markdown("")
            with c1:
                theme.empty_state(f"No data in the {env.title()} environment",
                                  "This model has no files registered for this environment.")
        elif a.empty:
            with c1:
                theme.empty_state("No data in the selected range", "Widen the time range or remove filters.")
        else:
            series = [("A", md.time_series(a, metric, freq), theme.SERIES_A)]
            if b is not None:
                series.append(("B", md.time_series(b, metric, freq), theme.SERIES_B))
            c1.plotly_chart(overtime_figure(series, metric, freq, start, end), width="stretch", key=K + "perf_chart")
            if metric in md.PERFORMANCE_METRICS and md.compute_metric(a, metric) is None:
                c1.caption(f"{metric} needs actuals: none of the {len(a):,} predictions in range has a matching actual "
                           f"(actuals cover {actual_range()}).")
        rng = f"{start:%b %d} to {end:%b %d}"
        c2.markdown(theme.stat(metric, fmt(md.compute_metric(a, metric), metric), rng), unsafe_allow_html=True)
        if b is not None:
            c2.markdown(theme.stat(f"{metric} B", fmt(md.compute_metric(b, metric), metric), b_env.title()),
                        unsafe_allow_html=True)

    with st.container(key="subtabs"):
        sub = st.segmented_control("View", SUBTABS, default=SUBTABS[0], key=K + "subtab", label_visibility="collapsed",
                                   width="stretch") or SUBTABS[0]
    if sub == "Table":
        table_view(a)
    elif sub == "Embeddings Projector":
        theme.empty_state("No embedding features", "This model logs no embedding vectors, so there is nothing to project.")
    elif sub == "Slices":
        slices_view(a, b, metric)
    else:
        more_charts(a, b)


def actual_range() -> str:
    if data.actuals is None or data.key is None:
        return "no actuals file"
    dates = loader.parse_id_date(data.actuals[data.key]).dropna()
    return f"{dates.min():%Y-%m-%d} → {dates.max():%Y-%m-%d}" if len(dates) else f"{len(data.actuals):,} rows"


def table_view(a: pd.DataFrame):
    with st.container(border=True):
        c1, c2 = st.columns([6, 1.3])
        c1.markdown("**Primary Dataset**")
        with c2.popover("Primary Columns", icon=":material/view_column:", width="stretch"):
            extra = st.multiselect("Add columns", data.features, key=K + "tbl_cols")
        if a.empty:
            theme.empty_state("No rows to show")
            return
        view = a.sort_values(md.TS, ascending=False).head(2000)
        scores = view[data.info.score_columns].round(4).to_numpy()
        table = pd.DataFrame({
            "timestamp": view[md.TS].dt.strftime("%m/%d/%Y, %I:%M:%S %p"),
            "prediction ID": view[data.key] if data.key else view.index,
            "prediction labels": view[md.PRED],
            "prediction scores": [json.dumps(dict(zip(data.info.class_names, map(float, r)))) for r in scores],
            "actual labels": view[md.ACTUAL],
        })
        for c in extra:
            table[c] = view[c].values
        st.dataframe(table, hide_index=True, width="stretch", height=420)
        st.caption(f"Showing {len(table):,} of {len(a):,} rows")


@st.dialog("Feature Details", width="large")
def feature_details(feature: str, a: pd.DataFrame, b: pd.DataFrame | None, metric: str):
    st.markdown(f"#### {feature}")
    sa = md.slice_metrics(a, feature, metric)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=sa["value"], y=sa["volume"], name="Volume A", marker_color=theme.SERIES_A, opacity=0.5, secondary_y=True)
    if sa["metric"].notna().any():
        fig.add_scatter(x=sa["value"], y=sa["metric"], name=f"{metric} A", mode="markers+lines",
                        line=dict(color=theme.SERIES_A), secondary_y=False)
    if b is not None and len(b):
        sb = md.slice_metrics(b, feature, metric)
        fig.add_bar(x=sb["value"], y=sb["volume"], name="Volume B", marker_color=theme.SERIES_B, opacity=0.5, secondary_y=True)
    fig.update_layout(barmode="group")
    fig.update_xaxes(type="category")
    st.plotly_chart(theme.style_fig(fig, 340), width="stretch")
    st.dataframe(sa.rename(columns={"metric": metric}), hide_index=True, width="stretch")


def slices_view(a: pd.DataFrame, b: pd.DataFrame | None, metric: str):
    left, right = st.columns([1, 3])
    with left.container(border=True, height=560):
        st.markdown("**Worst Performing Slices**")
        insights = md.worst_slices(a, data.features, metric) if metric in md.PERFORMANCE_METRICS else pd.DataFrame()
        if insights.empty:
            theme.empty_state("No Insights", "Insights need a performance metric and predictions with actuals.")
        for _, r in insights.iterrows():
            st.markdown(
                f'<div class="az-slice"><div><div class="n">{theme.esc(r["feature"])} = {theme.esc(r["value"])}</div>'
                f'<div class="d">Brings down model performance · {r["volume"]:,} rows</div></div>'
                f'<div class="i">↓{abs(r["impact"]):.0%}</div></div>', unsafe_allow_html=True)
    with right.container(border=True, height=560):
        st.markdown("**Performance Breakdown**")
        group = st.segmented_control("Group", ["Features", "Tags"], default="Features", key=K + "pb_group",
                                     label_visibility="collapsed") or "Features"
        if group == "Tags":
            theme.empty_state("No tags", "This model logs no tag columns.")
            return
        search = st.text_input("Search by name", key=K + "pb_search", label_visibility="collapsed",
                               placeholder="Search by name", icon=":material/search:")
        feats = [f for f in data.features if search.lower() in f.lower()]
        tables = {f: md.slice_metrics(a, f, metric) for f in feats}
        vals = pd.concat([t["metric"] for t in tables.values() if len(t)] or [pd.Series(dtype=float)]).dropna()
        vmin, vmax = (float(vals.min()), float(vals.max())) if len(vals) else (0.0, 1.0)
        if len(vals):
            scale = "".join(f'<span style="background:{theme.heat_color(i / 19)};width:14px;height:12px"></span>' for i in range(20))
            st.markdown(f'<div class="az-muted">{theme.esc(metric)} &nbsp; Worst <span class="az-heat" style="display:inline-flex;height:12px">'
                        f'{scale}</span> Best &nbsp; ({vmin:.4g} – {vmax:.4g})</div>', unsafe_allow_html=True)
        h1, h2, h3 = st.columns([2, 5, 1.6])
        h1.markdown('<span class="az-muted">Feature Name ↑</span>', unsafe_allow_html=True)
        h2.markdown('<span class="az-muted">Histogram</span>', unsafe_allow_html=True)
        for f in feats:
            t = tables[f]
            cells = [(r.value, None if pd.isna(r.metric) else r.metric, r.volume) for r in t.itertuples()]
            c1, c2, c3 = st.columns([2, 5, 1.6], vertical_alignment="center")
            c1.markdown(f"› &nbsp;{f}")
            c2.markdown(theme.heat_strip(cells, vmin, vmax), unsafe_allow_html=True)
            if c3.button("View Feature Details", key=K + f"fd_{f}", type="tertiary", icon=":material/chevron_right:",
                         icon_position="right"):
                feature_details(f, a, b, metric)
        st.caption(f"Showing {len(feats)} of {len(data.features)} items")


def more_charts(a: pd.DataFrame, b: pd.DataFrame | None):
    joined = a[a[md.ACTUAL].notna()]
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**Confusion Matrix**")
        if joined.empty:
            theme.empty_state("No actuals", "The confusion matrix needs predictions joined to actuals.")
        else:
            y, p = joined[md.ACTUAL].astype(str), joined[md.PRED].astype(str)
            labels = sorted(set(y) | set(p), key=loader._level_sort_key)
            cm = confusion_matrix(y, p, labels=labels)
            fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale="Teal", text=cm, texttemplate="%{text}"))
            fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
            st.plotly_chart(theme.style_fig(fig, 420), width="stretch")
    with c2.container(border=True):
        st.markdown("**Prediction Class Distribution**")
        dist = a[md.PRED].value_counts(normalize=True)
        fig = go.Figure()
        fig.add_bar(x=dist.index, y=dist.values, name="Prediction A", marker_color=theme.SERIES_A)
        if b is not None and len(b):
            db = b[md.PRED].value_counts(normalize=True)
            fig.add_bar(x=db.index, y=db.values, name="Prediction B", marker_color=theme.SERIES_B)
        if len(joined):
            da = joined[md.ACTUAL].value_counts(normalize=True)
            fig.add_bar(x=da.index, y=da.values, name="Actual A", marker_color=theme.GREEN)
        order = sorted(set(fig.data[0].x), key=loader._level_sort_key) if fig.data else []
        fig.update_xaxes(categoryorder="array", categoryarray=order)
        fig.update_layout(barmode="group", yaxis_tickformat=".0%")
        st.plotly_chart(theme.style_fig(fig, 420), width="stretch")
    if len(joined):
        with st.container(border=True):
            st.markdown("**Classification Quality (Evidently)**")
            frame = joined[[md.ACTUAL, md.PRED]].astype(str)
            res = cached_classification(frame, md.ACTUAL, md.PRED)
            cols = st.columns(4)
            for col, (k, v) in zip(cols, res["headline"].items()):
                col.markdown(theme.stat(k, f"{v:.4f}", "macro" if k != "Accuracy" else ""), unsafe_allow_html=True)
            st.dataframe(res["per_label"], hide_index=True, width="stretch")
            theme.evidently_report(res["html"], K + "cls", f"{model_id}_classification.html")


# =========================================================================== Drift
def baseline_popover():
    base = dict(model.get("baseline", {}))
    with st.popover(f"Baseline  {base.get('type', 'none').replace('_', ' ')}", icon=":material/history:", width="stretch"):
        types = ["training", "production_range", "production_slice"]
        names = {"training": "Training environment", "production_range": "Production – fixed time range",
                 "production_slice": "Production – slice comparison"}
        btype = st.radio("Baseline", types, index=types.index(base["type"]) if base.get("type") in types else 1,
                         format_func=names.get, key=K + "b_type")
        new = {"type": btype}
        prod = data.env("production")
        if btype == "production_range":
            ext = md.time_extent(prod)
            if ext:
                rng = st.date_input("Baseline range", value=(ext[0].date(), ext[1].date()), key=K + "b_range")
                if isinstance(rng, (tuple, list)) and len(rng) == 2:
                    new.update(start=str(rng[0]), end=str(rng[1]))
            st.caption("Without a range, data before the current window is used.")
        elif btype == "production_slice":
            cands = [c for c in data.features if 2 <= prod[c].nunique() <= 30] if len(prod) else []
            if cands:
                col = st.selectbox("Column", cands, index=cands.index(base["column"]) if base.get("column") in cands else 0,
                                   key=K + "b_col")
                values = sorted(prod[col].astype(str).unique(), key=loader._level_sort_key)
                bv = st.selectbox("Baseline value", values, key=K + "b_bv",
                                  index=values.index(str(base["baseline_value"])) if str(base.get("baseline_value")) in values else 0)
                cv = st.selectbox("Current value", values, key=K + "b_cv",
                                  index=values.index(str(base["current_value"])) if str(base.get("current_value")) in values else len(values) - 1)
                new.update(column=col, baseline_value=bv, current_value=cv)
        elif data.env("training").empty:
            st.warning("No training data is registered for this model.")
        if st.button("Save baseline", type="primary", key=K + "b_save"):
            registry.update_model(model_id, baseline=new)
            st.rerun()
    return base


def drift_tab():
    t1, t2, t3, t4, _ = st.columns([1.3, 2, 2.2, 1.4, 2.5])
    with t1:
        env = env_select(K + "drift_env")
    env_df = data.env(env)
    with t2:
        start, end = date_range(env_df, K + f"drift_range_{env}")
    with t3:
        baseline = baseline_popover()
    method_name = t4.selectbox("Metric", list(DRIFT_METHODS), key=K + "drift_method", label_visibility="collapsed",
                               format_func=lambda m: f"Metric  {m}")
    method = DRIFT_METHODS[method_name]
    filter_chips()
    current = md.apply_filters(env_df, st.session_state[K + "filters"], start, end)
    ref, cur, desc = md.drift_frames(data, baseline, current)
    st.markdown(f'<div class="az-muted">Baseline: {theme.md_code(desc)} · {len(ref):,} rows &nbsp;|&nbsp; '
                f'Current: {env.title()} {start:%b %d} – {end:%b %d} · {len(cur):,} rows</div>', unsafe_allow_html=True)
    if ref.empty or cur.empty:
        theme.empty_state("No drift to compute", "Both the baseline and the current window need data. "
                          "Change the baseline (top bar) or the time range.")
        return
    drift, skipped = monitors.drift_report(data, ref, cur, method, baseline)
    if drift is None:
        theme.empty_state("No comparable columns", "Every column was skipped; see the reasons below.")
        st.dataframe(pd.DataFrame(skipped.items(), columns=["column", "reason"]), hide_index=True)
        return
    table = drift["table"].copy()
    table["feature"] = table["column"].map(label)
    pred_row = table[table["column"] == md.PRED]
    freq = md.resolve_freq(start, end, "auto")

    with st.container(border=True):
        c1, c2 = st.columns([6, 1])
        c1.markdown("**Prediction Drift**")
        over = cached_drift_over_time(ref[[md.PRED]], cur[[md.PRED, md.TS]], md.PRED, False, md.TS, freq, method)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=over["bucket"], y=over["volume"], name="Traffic", marker_color=theme.SERIES_A, opacity=0.18, secondary_y=True)
        fig.add_scatter(x=over["bucket"], y=over["drift"], name=f"{method_name}", mode="lines+markers",
                        line=dict(color=theme.SERIES_A, width=2), secondary_y=False)
        if len(pred_row):
            fig.add_hline(y=float(pred_row["threshold"].iloc[0]), line_dash="dash", line_color=theme.RED,
                          annotation_text="threshold", annotation_font_color=theme.RED)
        fig.update_yaxes(title_text=method_name, secondary_y=False, rangemode="tozero")
        fig.update_yaxes(title_text="Traffic", secondary_y=True, showgrid=False)
        c1.plotly_chart(theme.time_axis(theme.style_fig(fig, 240), start, end, freq), width="stretch")
        if len(pred_row):
            r = pred_row.iloc[0]
            c2.markdown(theme.stat(f"Prediction {method_name}", f"{r['drift_score']:.4f}",
                                   "Drifted" if r["drift_detected"] else "Within threshold"), unsafe_allow_html=True)
        elif skipped.get(md.PRED) == md.IDENTICAL_REASON:
            c2.markdown(theme.stat(f"Prediction {method_name}", "0.0000", "Same single label in both"),
                        unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**Distribution Comparison** · prediction label")
        st.plotly_chart(distribution_fig(md.PRED, ref, cur, False), width="stretch")
    with c2.container(border=True):
        st.markdown(f"**Prediction Score Drift** · {method_name} per class")
        score_cols = data.info.score_columns
        sd = monitors.cached_drift(ref[score_cols], cur[score_cols], score_cols, [], 0.5, method, method)
        st_table = sd["table"].assign(**{"class": lambda t: t["column"].str.replace("score_", "", regex=False)})
        st.dataframe(st_table[["class", "drift_score", "threshold", "drift_detected"]]
                     .rename(columns={"drift_score": method_name, "drift_detected": "drifted"}),
                     hide_index=True, width="stretch", height=300)

    with st.container(border=True):
        st.markdown("**Feature Drift**")
        feats = table[table["column"] != md.PRED].sort_values("drift_score", ascending=False)
        c1, c2 = st.columns([1.2, 2])
        with c1:
            show = feats[["feature", "drift_score", "threshold", "drift_detected"]].rename(
                columns={"drift_score": method_name, "drift_detected": "drifted"})
            st.dataframe(show.style.map(lambda v: f"color:{theme.RED};font-weight:600" if v is True else "", subset=["drifted"])
                         .format({method_name: "{:.4f}", "threshold": "{:.2f}"}),
                         hide_index=True, width="stretch", height=420)
        with c2:
            f = st.selectbox("Feature", feats["column"].tolist(), key=K + "drift_feat")
            is_num = f in data.numerical
            st.plotly_chart(distribution_fig(f, ref, cur, is_num), width="stretch")
            fo = cached_drift_over_time(ref[[f]], cur[[f, md.TS]], f, is_num, md.TS, freq, method)
            fig = go.Figure(go.Scatter(x=fo["bucket"], y=fo["drift"], mode="lines+markers", line=dict(color=theme.SERIES_A)))
            fig.update_layout(title=f"{f} drift over time", yaxis_title=method_name)
            fig.update_yaxes(rangemode="tozero")
            st.plotly_chart(theme.time_axis(theme.style_fig(fig, 200), start, end, freq), width="stretch")
        disjoint = [label(c) for c in feats["column"] if set(ref[c].astype(str)).isdisjoint(set(cur[c].astype(str)))]
        if disjoint:
            st.caption("No shared values between baseline and current, so drift here reflects how the windows were "
                       "chosen rather than a data change: " + ", ".join(disjoint))
        if skipped:
            with st.expander(f"Not compared ({len(skipped)})"):
                st.dataframe(pd.DataFrame([(label(k), v) for k, v in skipped.items()], columns=["column", "reason"]),
                             hide_index=True, width="stretch")
        theme.evidently_report(drift["html"], K + "drift", f"{model_id}_drift.html")


def distribution_fig(col: str, ref: pd.DataFrame, cur: pd.DataFrame, numerical: bool):
    fig = go.Figure()
    if numerical:
        fig.add_histogram(x=ref[col], name="Baseline", histnorm="probability", marker_color=theme.MUTED, opacity=0.6)
        fig.add_histogram(x=cur[col], name="Current", histnorm="probability", marker_color=theme.SERIES_A, opacity=0.6)
        fig.update_layout(barmode="overlay")
    else:
        r = ref[col].astype(str).value_counts(normalize=True)
        c = cur[col].astype(str).value_counts(normalize=True)
        order = sorted(set(r.index) | set(c.index), key=loader._level_sort_key)
        fig.add_bar(x=order, y=[r.get(v, 0) for v in order], name="Baseline", marker_color=theme.MUTED)
        fig.add_bar(x=order, y=[c.get(v, 0) for v in order], name="Current", marker_color=theme.SERIES_A)
        fig.update_layout(barmode="group")
        fig.update_xaxes(type="category")
    fig.update_layout(yaxis_tickformat=".0%")
    return theme.style_fig(fig, 260)


# =========================================================================== Monitor
@st.dialog("New Monitor")
def new_monitor_dialog():
    category = st.selectbox("Type", ["Performance", "Drift", "Data Quality"])
    metrics = {"Performance": md.ALL_METRICS, "Drift": ["PSI"], "Data Quality": ["Percent Empty", "New Values", "Percent With Actuals"]}[category]
    metric = st.selectbox("Metric", metrics)
    dim = st.selectbox("Dimension", data.features + [md.PRED], format_func=label) if metric in ("PSI", "Percent Empty", "New Values") else None
    op = st.radio("Trigger when value is", [">", "<"], horizontal=True, format_func={">": "above", "<": "below"}.get)
    thr = st.number_input("Threshold", value=0.1 if metric == "PSI" else 0.7, step=0.05, format="%.4f")
    name = st.text_input("Monitor name", value=f"{metric}{' · ' + label(dim) if dim else ''}")
    if st.button("Create monitor", type="primary"):
        custom = model.get("custom_monitors", []) + [
            {"name": name, "category": category, "metric": metric, "dimension": dim, "operator": op, "threshold": thr}]
        registry.update_model(model_id, custom_monitors=custom)
        st.rerun()


def monitor_tab():
    mon = monitors.evaluate(model)
    counts = mon["status"].value_counts() if len(mon) else pd.Series(dtype=int)
    c = st.columns([1, 1, 1, 3, 1.3])
    for col, s in zip(c[:3], ["Triggered", "No Data", "Healthy"]):
        col.markdown(theme.stat(s, str(int(counts.get(s, 0))), "monitors"), unsafe_allow_html=True)
    if c[4].button("New Monitor", icon=":material/add:", type="primary", width="stretch"):
        new_monitor_dialog()

    with st.container(border=True):
        st.markdown("**Managed Monitors**")
        managed = dict(model.get("managed_monitors", {}))
        cols = st.columns(4)
        changed = False
        for col, k in zip(cols, ["performance", "drift", "data_quality"]):
            v = col.toggle(k.replace("_", " ").title(), value=managed.get(k, False), key=K + f"mm_{k}")
            changed |= v != managed.get(k, False)
            managed[k] = v
        if changed:
            registry.update_model(model_id, managed_monitors=managed)
            st.rerun()
        ext = md.time_extent(data.env("production"))
        st.caption("Evaluated on the latest {} days of available production data{}; drift uses the saved baseline. "
                   "Thresholds: accuracy < {}, PSI > {}, % empty > 0, new values > 0, actuals coverage < {:.0%}."
                   .format(monitors.EVALUATION_DAYS, f" (ending {ext[1]:%Y-%m-%d %H:%M})" if ext else "",
                           monitors.ACCURACY_THRESHOLD, monitors.PSI_THRESHOLD, monitors.COVERAGE_THRESHOLD))

    cat = st.segmented_control("Type", ["All", "Performance", "Drift", "Data Quality"], default="All", key=K + "mon_cat") or "All"
    view = mon if cat == "All" else mon[mon["category"] == cat]
    theme.monitor_table(view)
    customs = model.get("custom_monitors", [])
    if customs:
        with st.expander("Manage custom monitors"):
            name = st.selectbox("Custom monitor", [c["name"] for c in customs])
            if st.button("Delete monitor", type="secondary"):
                registry.update_model(model_id, custom_monitors=[c for c in customs if c["name"] != name])
                st.rerun()


# =========================================================================== Dashboard
def dashboard_tab():
    prod = data.env("production")
    envs = data.available_envs
    total = sum(len(data.env(e)) for e in envs)
    joined = sum(int(data.env(e)[md.ACTUAL].notna().sum()) for e in envs)
    cols = st.columns(5)
    stats = [("Predictions", f"{total:,}", ", ".join(e.title() for e in envs)),
             ("Actuals received", f"{len(data.actuals):,}" if data.actuals is not None else "0", actual_range()),
             ("Predictions with actuals", f"{joined:,}", f"{joined / total:.1%}" if total else ""),
             ("Classes", str(len(data.info.class_names)) if data.info else "0", model["type"]),
             ("Features", str(len(data.features)), f"{len(data.categorical)} categorical · {len(data.numerical)} numeric")]
    for col, s in zip(cols, stats):
        with col.container(border=True):
            st.markdown(theme.stat(*s), unsafe_allow_html=True)
    if prod.empty:
        theme.empty_state("No production data")
        return
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**Prediction Volume by Day**")
        fig = go.Figure()
        lo = hi = None
        for e in envs:
            v = data.env(e).groupby(data.env(e)[md.TS].dt.floor("D")).size()
            fig.add_bar(x=v.index, y=v.values, name=e.title(), marker_color=theme.ENV_COLORS[e])
            ext = md.time_extent(data.env(e))
            lo, hi = (min(lo, ext[0]) if lo else ext[0]), (max(hi, ext[1]) if hi else ext[1])
        st.plotly_chart(theme.time_axis(theme.style_fig(fig, 280), lo.normalize() - pd.Timedelta(days=3),
                                        hi.normalize() + pd.Timedelta(days=3), "D"), width="stretch")
    with c2.container(border=True):
        st.markdown("**Average Score per Class** · production")
        means = prod[data.info.score_columns].mean()
        fig = go.Figure(go.Scatter(x=data.info.class_names, y=means.values, mode="lines+markers", line=dict(color=theme.SERIES_A)))
        st.plotly_chart(theme.style_fig(fig, 280), width="stretch")
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**Prediction Label Distribution** · production")
        d = prod[md.PRED].value_counts()
        order = sorted(d.index, key=loader._level_sort_key)
        fig = go.Figure(go.Bar(x=order, y=[d[o] for o in order], marker_color=theme.SERIES_A))
        st.plotly_chart(theme.style_fig(fig, 280), width="stretch")
    with c2.container(border=True):
        st.markdown("**Data Quality Checks**")
        original = prod.drop(columns=[c for c in md.RESERVED if c in prod.columns])
        checks = quality.prediction_checks(original, data.key, data.info).assign(dataset="predictions")
        if data.actuals is not None and data.key:
            num = [c for c in data.actuals.columns if c != data.key and pd.api.types.is_numeric_dtype(data.actuals[c])]
            checks = pd.concat([checks, quality.actual_checks(data.actuals, data.key, data.actual_label_column, num)
                               .assign(dataset="actuals")], ignore_index=True)
        st.dataframe(checks[["dataset", "check", "status", "value", "detail"]].style.map(
            lambda v: f"color:{theme.GREEN if v == 'PASS' else theme.RED if v == 'FAIL' else theme.MUTED};font-weight:600",
            subset=["status"]), hide_index=True, width="stretch", height=280)
    with st.container(border=True):
        st.markdown("**Data Summary (Evidently)** · production")
        num = [c for c in data.numerical] + data.info.score_columns
        cat = [c for c in data.categorical if prod[c].nunique() < len(prod)]
        summary = cached_summary(prod, num, cat)
        cols = st.columns(6)
        for col, (k, v) in zip(cols, list(summary["dataset"].items())[:6]):
            col.markdown(theme.stat(k.replace("_", " ").title(), f"{v:,.4g}" if isinstance(v, float) else f"{v:,}"), unsafe_allow_html=True)
        theme.evidently_report(summary["html"], K + "summary", f"{model_id}_data_summary.html")


{"Performance": performance_tab, "Drift": drift_tab, "Monitor": monitor_tab, "Dashboard": dashboard_tab}.get(
    tab, lambda: theme.empty_state("No embedding features", "This model logs no embedding vectors."))()
