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
DRIFT_METHODS = monitors.DRIFT_METHODS
EVAL_WINDOWS = {"24 hours": pd.Timedelta(hours=24), "72 hours": pd.Timedelta(hours=72), "7 days": pd.Timedelta(days=7)}
STEP = {"h": pd.Timedelta(hours=1), "D": pd.Timedelta(days=1), "W-MON": pd.Timedelta(days=7)}
cached_classification = st.cache_data(show_spinner=False)(er.run_classification)
cached_summary = st.cache_data(show_spinner=False)(er.run_summary)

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


def dim_label(col: str) -> str:
    return "Prediction" if col == md.PRED else label(col)


# =========================================================================== header
default_tab = st.query_params.get("tab", "Performance")
monitor_param = st.query_params.get("monitor") if default_tab == "Monitor" else None
if monitor_param is None:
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

    with st.container(key="model_tabs"):
        tab = st.radio("Tab", TABS, index=TABS.index(default_tab) if default_tab in TABS else 0, horizontal=True,
                       label_visibility="collapsed", key=K + "tab")
    st.query_params["tab"] = tab
    st.query_params.pop("monitor", None)
else:
    tab = "Monitor"


# =========================================================================== shared toolbar pieces
def env_select(key: str) -> str:
    with st.container(key="env_select"):
        return st.selectbox("Environment", registry.ENVIRONMENTS, format_func=str.title, key=key,
                            label_visibility="collapsed")


def date_range(df: pd.DataFrame, key: str):
    if key not in st.session_state:
        extent = md.time_extent(df)
        end = extent[1].date() if extent else date.today()
        st.session_state[key] = (end - timedelta(days=7), end)
    value = st.date_input("Time range", format="MM/DD/YYYY", key=key, label_visibility="collapsed")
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


def version_select(df: pd.DataFrame, key: str) -> str:
    return st.selectbox("Version", ["All versions"] + md.model_versions(df), key=key, label_visibility="collapsed",
                        format_func=lambda x: "Version  all versions" if x == "All versions" else f"Version  {x}")


def version_filter(df: pd.DataFrame, key: str) -> pd.DataFrame:
    return md.filter_version(df, version_select(df, key))


def toolbar_label(col, text: str) -> None:
    col.markdown(f'<div class="az-label">{theme.esc(text)}</div>', unsafe_allow_html=True)


def fmt(v, metric: str = "") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "No data"
    if "Volume" in metric:
        return f"{v:,.0f}"
    return f"{v:.4f}"


# =========================================================================== Performance
def context_pad(start, end) -> pd.Timedelta:
    return max(pd.Timedelta(days=1), (pd.Timestamp(end) - pd.Timestamp(start)) / 8).ceil("D")


def shift_range(key: str, action: str):
    s, e = st.session_state[key] if len(st.session_state[key]) == 2 else (st.session_state[key][0],) * 2
    span = e - s + timedelta(days=1)
    if action == "back":
        s, e = s - span, e - span
    elif action == "forward":
        s, e = s + span, e + span
    elif action == "zoom_in" and span > timedelta(days=1):
        half = span // 4
        s, e = s + half, e - half
    elif action == "zoom_out":
        half = span // 2
        s, e = s - half, e + half
    st.session_state[key] = (s, e)


def range_nav(key: str):
    with st.container(key="primary_nav", horizontal=True, horizontal_alignment="right", gap="small"):
        for action, icon, tip in [("back", ":material/chevron_left:", "Previous period"),
                                  ("zoom_in", ":material/zoom_in:", "Zoom in"),
                                  ("zoom_out", ":material/zoom_out:", "Zoom out"),
                                  ("forward", ":material/chevron_right:", "Next period")]:
            st.button("", icon=icon, help=tip, key=f"{key}_{action}", on_click=shift_range, args=(key, action))


def overtime_figure(series: list[tuple[str, pd.DataFrame, str]], metric: str, freq: str, start, end):
    """Arize Primary Dataset chart: metric line over traffic bars, with the selected range boxed in context."""
    sel_lo, sel_hi = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    pad = context_pad(start, end)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for name, ts, color in series:
        if ts.empty:
            continue
        inside = (ts["bucket"] >= sel_lo) & (ts["bucket"] < sel_hi)
        fig.add_bar(x=ts["bucket"] + STEP[freq] / 2, y=ts["volume"], name=f"Traffic {name}", secondary_y=False,
                    marker_color=[color if i else theme.TRAFFIC for i in inside], opacity=0.45,
                    hovertemplate="%{x|%m/%d/%Y, %I:%M %p}<br>Traffic %{y:,}<extra></extra>")
        if ts["value"].notna().any():
            fig.add_scatter(x=ts["bucket"] + STEP[freq] / 2, y=ts["value"], name=f"{metric} {name}", secondary_y=True,
                            mode="lines+markers", line=dict(color=color, width=2), marker=dict(size=5),
                            connectgaps=False, hovertemplate=f"%{{x|%m/%d/%Y}}<br>{metric} %{{y:.4f}}<extra></extra>")
    fig.add_vrect(x0=sel_lo, x1=sel_hi, fillcolor=theme.SERIES_A, opacity=0.07, line_width=0, layer="below")
    fig.add_vrect(x0=sel_lo, x1=sel_hi, fillcolor="rgba(0,0,0,0)", line=dict(color=theme.SERIES_A, width=2))
    fig.update_yaxes(title_text="Traffic", secondary_y=False, showgrid=False, rangemode="tozero", side="right")
    fig.update_yaxes(title_text=metric, secondary_y=True, side="left", showgrid=True, gridcolor="#1F1F25",
                     rangemode="tozero")
    fig.update_layout(barmode="overlay", dragmode=False)
    fig = theme.time_axis(theme.style_fig(fig, height=260), sel_lo - pad, pd.Timestamp(end) + pad, freq)
    fig.update_xaxes(range=[sel_lo - pad, sel_hi + pad])
    return fig


def performance_tab():
    t1, t2, t3, _, t5 = st.columns([1.3, 1.6, 2, 3, 1.1])
    with t1:
        env = env_select(K + "perf_env")
    env_df, env_note = md.performance_frame(data, env)
    range_key = K + f"perf_range7_{env}" + ("_actuals" if env_note else "")
    with t2:
        env_df = version_filter(env_df, K + "perf_version")
    with t3:
        start, end = date_range(env_df, range_key)
    with t5.popover("Compare", icon=":material/compare_arrows:", width="stretch"):
        compare = st.toggle("Add comparison dataset (B)", key=K + "cmp_on")
        b_env = st.selectbox("Environment", registry.ENVIRONMENTS, format_func=str.title, key=K + "cmp_env")
        b_col = st.selectbox("Slice (optional)", ["(none)"] + data.features, key=K + "cmp_col")
        b_val = None
        if b_col != "(none)" and b_col in data.env(b_env):
            b_val = st.selectbox("Value", sorted(data.env(b_env)[b_col].astype(str).unique(), key=loader._level_sort_key),
                                 key=K + "cmp_val")

    m1, m3, _ = st.columns([1.8, 1.1, 6])
    metric = m1.selectbox("Metric", md.ALL_METRICS, index=md.ALL_METRICS.index("Prediction Score Average"),
                          key=K + "metric", format_func=lambda m: f"Metric  {m}", label_visibility="collapsed")
    with m3:
        filters = filter_controls(env_df)
    filter_chips()
    if env_note:
        st.caption(env_note)

    pad = context_pad(start, end)
    a = md.apply_filters(env_df, filters, start, end)
    a_ctx = md.apply_filters(env_df, filters, pd.Timestamp(start) - pad, pd.Timestamp(end) + pad)
    b = b_ctx = None
    if compare:
        b_df = data.env(b_env)
        b_filters = [{"column": b_col, "op": "is", "values": [b_val]}] if b_val is not None else []
        b = md.apply_filters(b_df, b_filters, start if b_env == env else None, end if b_env == env else None)
        b_ctx = md.apply_filters(b_df, b_filters, pd.Timestamp(start) - pad if b_env == env else None,
                                 pd.Timestamp(end) + pad if b_env == env else None)

    with st.container(border=True):
        h1, h2, h3 = st.columns([6, 1.8, 0.9], vertical_alignment="center")
        h1.markdown("**Primary Dataset**")
        with h2:
            range_nav(range_key)
        gran = h3.selectbox("Granularity", list(md.GRANULARITY), index=2, key=K + "gran", label_visibility="collapsed")
        freq = md.resolve_freq(start, end, gran)
        c1, c2 = st.columns([6, 1])
        if env_df.empty:
            c1.markdown("")
            with c1:
                theme.empty_state(f"No data in the {env.title()} environment",
                                  "Register training predictions to populate Training, or actuals to inspect delayed labels here.")
        elif a.empty:
            with c1:
                theme.empty_state("No data in the selected range", "Widen the time range or remove filters.")
        else:
            series = [("A", md.time_series(a_ctx, metric, freq), theme.SERIES_A)]
            if b_ctx is not None:
                series.append(("B", md.time_series(b_ctx, metric, freq), theme.SERIES_B))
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
            extra_opts = [c for c in list(dict.fromkeys(data.features + [c for c in a.columns
                      if c not in md.RESERVED and not str(c).startswith("score_")])) if c in a.columns]
            extra = st.multiselect("Add columns", extra_opts, key=K + "tbl_cols")
        if a.empty:
            theme.empty_state("No rows to show")
            return
        view = a.sort_values(md.TS, ascending=False).head(2000) if md.TS in a.columns else a.head(2000)
        pid = data.key if data.key and data.key in view.columns else ("prediction_id" if "prediction_id" in view.columns else None)
        ts = view[md.TS].dt.strftime("%m/%d/%Y, %I:%M:%S %p") if md.TS in view.columns else ""
        pred = view[md.PRED] if md.PRED in view.columns else "—"
        actual = view[md.ACTUAL] if md.ACTUAL in view.columns else "—"
        table = pd.DataFrame({
            "timestamp": ts,
            "prediction ID": view[pid] if pid else view.index,
            "prediction labels": pred,
            "actual labels": actual,
        })
        score_cols = data.info.score_columns if data.info else []
        if score_cols and all(c in view.columns for c in score_cols):
            scores = view[score_cols].round(4).to_numpy()
            table.insert(3, "prediction scores",
                         [json.dumps(dict(zip(data.info.class_names, map(float, r)))) for r in scores])
        elif "actual_count" in view.columns:
            table["actual count"] = view["actual_count"].values
        for c in extra:
            if c in view.columns:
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
def model_baseline_popover():
    base = md.normalize_baseline(model.get("baseline"))
    with st.popover("", icon=":material/settings:", help="Edit the Model Baseline", width="stretch"):
        st.markdown("**Model Baseline**")
        st.caption("Saved on the model and used by the managed drift monitors and by custom monitors that compare "
                   "against the Model Baseline.")
        env = st.radio("Dataset", registry.ENVIRONMENTS, format_func=str.title, horizontal=True, key=K + "mb_env",
                       index=registry.ENVIRONMENTS.index(base["env"]))
        new = {"type": "model", "env": env}
        if env == "production":
            c1, c2 = st.columns(2)
            weeks = c1.number_input("Weeks of production data", 1, 52, int(base.get("weeks", 2)), key=K + "mb_weeks")
            delay = c2.number_input("Delayed by (days)", 0, 365, int(base.get("delay_days", 3)), key=K + "mb_delay")
            new.update(weeks=int(weeks), delay_days=int(delay))
            st.caption("The window ends that many days before the selected current range starts, so it does not overlap.")
        elif data.env("training").empty:
            st.warning("No training data is registered for this model.")
        if st.button("Save Model Baseline", type="primary", key=K + "mb_save"):
            registry.update_model(model_id, baseline=new)
            st.rerun()


def custom_baseline_popover(key: str) -> dict:
    with st.popover("Custom Baseline", icon=":material/date_range:", width="stretch"):
        env = st.selectbox("Environment", registry.ENVIRONMENTS, format_func=str.title, key=key + "env")
        ext = md.time_extent(data.env(env))
        if ext is None:
            st.warning(f"No {env} data is registered for this model.")
            return {"type": "custom", "env": env, "start": "1900-01-01", "end": "1900-01-01"}
        lo, hi = ext[0].date(), ext[1].date()
        default = (lo, min(hi, lo + timedelta(days=13)))
        rng = st.date_input("Baseline range", value=default, min_value=lo, max_value=hi, format="MM/DD/YYYY",
                            key=key + f"range_{env}")
        s, e = (rng[0], rng[1]) if isinstance(rng, (tuple, list)) and len(rng) == 2 else default
        st.caption(f"{env.title()} {s:%b %d} – {e:%b %d}")
    return {"type": "custom", "env": env, "start": str(s), "end": str(e)}


def distribution_fig(col: str, ref: pd.DataFrame, cur: pd.DataFrame, numerical: bool, height: int = 280):
    fig = go.Figure()
    names = ("Current Distribution", "Baseline Distribution")
    if numerical:
        fig.add_histogram(x=cur[col], name=names[0], histnorm="probability", marker_color=theme.SERIES_A, opacity=0.75)
        fig.add_histogram(x=ref[col], name=names[1], histnorm="probability", marker_color=theme.SERIES_B, opacity=0.75)
        fig.update_layout(barmode="group")
    else:
        c = cur[col].astype(str).value_counts(normalize=True)
        r = ref[col].astype(str).value_counts(normalize=True)
        order = sorted(set(r.index) | set(c.index), key=loader._level_sort_key)
        fig.add_bar(x=order, y=[c.get(v, 0) for v in order], name=names[0], marker_color=theme.SERIES_A,
                    hovertemplate="%{x}<br>Current Distribution %{y:.1%}<extra></extra>")
        fig.add_bar(x=order, y=[r.get(v, 0) for v in order], name=names[1], marker_color=theme.SERIES_B,
                    hovertemplate="%{x}<br>Baseline Distribution %{y:.1%}<extra></extra>")
        fig.update_layout(barmode="group", bargap=0.15, bargroupgap=0)
        fig.update_xaxes(type="category")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Prediction Volume %" if col == md.PRED else "% of rows")
    fig = theme.style_fig(fig, height)
    fig.update_layout(legend=dict(yanchor="bottom", y=1.0), margin=dict(t=30))
    return fig


def bucket_ends(start, end, freq: str) -> list[pd.Timestamp]:
    step = STEP[freq]
    first = pd.Timestamp(start).floor("D")
    if freq == "W-MON":
        first -= pd.Timedelta(days=first.weekday())
    buckets = pd.date_range(first, pd.Timestamp(end) + pd.Timedelta(days=1), freq=step, inclusive="left")
    return [b + step for b in buckets]


def drift_over_time_fig(hist: pd.DataFrame, freq: str, window_name: str, eval_end: pd.Timestamp, threshold: float,
                        method_name: str, perf: pd.DataFrame | None, perf_metric: str, start, end):
    step = STEP[freq]
    mid = [e - step / 2 for e in hist["end"]]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=mid, y=hist["volume"], name="Traffic", marker_color=theme.TRAFFIC, opacity=0.75, secondary_y=False,
                hovertemplate="%{x|%m/%d/%Y, %I:%M %p}<br>Traffic %{y:,}<extra></extra>")
    fig.add_scatter(x=mid, y=hist["drift"], name=method_name, mode="lines+markers", secondary_y=True,
                    line=dict(color=theme.SERIES_A, width=2), marker=dict(size=6), connectgaps=False,
                    hovertemplate=f"%{{x|%m/%d/%Y}}<br>{method_name} %{{y:.4f}}<extra></extra>")
    if perf is not None and perf["value"].notna().any():
        fig.add_scatter(x=[b + step / 2 for b in perf["bucket"]], y=perf["value"], name=perf_metric, secondary_y=True,
                        mode="lines+markers", line=dict(color=theme.AMBER, width=1.5, dash="dot"), marker=dict(size=4))
    fig.add_hline(y=threshold, line_dash="dash", line_color=theme.RED, line_width=1, secondary_y=True,
                  annotation_text=f"threshold {threshold:g}", annotation_font_color=theme.RED, annotation_position="top left")
    window = EVAL_WINDOWS[window_name]
    fig.add_vrect(x0=eval_end - window, x1=eval_end, fillcolor=theme.ORANGE, opacity=0.16, line_width=0, layer="below")
    fig.add_vrect(x0=eval_end - window, x1=eval_end, fillcolor="rgba(0,0,0,0)", line=dict(color=theme.ORANGE, width=2))
    fig.add_scatter(x=[eval_end], y=[0], mode="markers", name=f"Evaluation Window ({window_name})", secondary_y=True,
                    marker=dict(color=theme.ORANGE, size=11, symbol="circle", line=dict(color="#FFF", width=1)),
                    hovertemplate="Evaluation window ends %{x|%m/%d/%Y, %I:%M %p}<extra></extra>")
    top = max([threshold * 1.3] + [v for v in hist["drift"].dropna()] + ([1] if perf is not None else []))
    fig.update_yaxes(title_text="Traffic", secondary_y=False, showgrid=False, rangemode="tozero", side="right")
    fig.update_yaxes(title_text=method_name, secondary_y=True, range=[0, top * 1.1], side="left", showgrid=True,
                     gridcolor="#1F1F25")
    fig.update_layout(clickmode="event+select", dragmode=False, barmode="overlay")
    return theme.time_axis(theme.style_fig(fig, 300), start, end, freq)


def drift_breakdown(ref: pd.DataFrame, cur: pd.DataFrame, cur_all: pd.DataFrame, method: str, method_name: str,
                    threshold: float, ends: list[pd.Timestamp], window: pd.Timedelta, freq: str, start, end,
                    eval_end: pd.Timestamp):
    with st.container(border=True):
        h1, h2, h3 = st.columns([3, 2.5, 1.8])
        h1.markdown("**Drift Breakdown**")
        search = h2.text_input("Search", key=K + "db_search", label_visibility="collapsed",
                               placeholder="Search features and tags", icon=":material/search:")
        h3.markdown(f'<div class="az-muted" style="text-align:right;padding-top:8px">{eval_end:%m/%d/%Y %I:%M %p}</div>',
                    unsafe_allow_html=True)
        group = st.segmented_control("Group", ["Features", "Tags"], default="Features", key=K + "db_group",
                                     label_visibility="collapsed") or "Features"
        if group == "Tags":
            theme.empty_state("No tags", "This model logs no tag columns.")
            return
        drift, skipped = monitors.drift_report(data, ref, cur, method)
        if drift is None:
            theme.empty_state("No comparable features", "Every feature was skipped; see the reasons below.")
            table = pd.DataFrame(columns=["column", "drift_score"])
        else:
            table = drift["table"]
        feats = table[table["column"] != md.PRED].copy()
        feats["drift_score"] = feats["drift_score"].astype(float)
        above = feats[(feats["drift_score"] >= threshold) & feats["column"].str.contains(search, case=False, regex=False)]
        above = above.sort_values("drift_score", ascending=False)
        n_total = len(feats) + len([c for c in skipped if c != md.PRED])
        st.caption(f"Showing {len(above)} of {n_total} features with {method_name} ≥ {threshold:g} in the evaluation "
                   f"window; {len(feats) - len(above)} below the threshold are hidden"
                   + (f", {len([c for c in skipped if c != md.PRED])} could not be compared." if skipped else "."))
        if above.empty:
            theme.empty_state("No feature drift at or above the threshold",
                              f"No feature reaches {method_name} {threshold:g}. Lower the drift threshold in the "
                              "toolbar to see smaller shifts.")
        else:
            top = float(above["drift_score"].max()) or 1.0
            rows = []
            for r in above.itertuples():
                bar = f'<span class="az-bar" style="width:{max(4, 160 * r.drift_score / top):.0f}px"></span>'
                kind = "numerical" if r.column in data.numerical else "categorical"
                rows.append(f"<tr><td>{theme.esc(r.column)}</td><td>{r.drift_score:.4f} &nbsp;{bar}</td>"
                            f"<td>{kind}</td><td>{theme.status_pill('Triggered')}</td></tr>")
            st.markdown('<table class="az-table"><thead><tr><th>Feature Name</th>'
                        f'<th>Drift ({theme.esc(method_name)}) ↓</th><th>Data Type</th><th>Status (≥ {threshold:g})</th>'
                        f'</tr></thead><tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)
            f = st.selectbox("Feature details", above["column"].tolist(), key=K + "drift_feat")
            is_num = f in data.numerical
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Distribution Comparison** · {f}")
                st.plotly_chart(distribution_fig(f, ref, cur, is_num, 260), width="stretch")
            with c2:
                st.markdown(f"**{f} drift over time**")
                fo = monitors.cached_rolling_drift(ref, cur_all, f, is_num, md.TS, ends, window, method)
                fig = go.Figure(go.Scatter(x=[e - STEP[freq] / 2 for e in fo["end"]], y=fo["drift"], mode="lines+markers",
                                           line=dict(color=theme.SERIES_A), name=method_name))
                fig.add_hline(y=threshold, line_dash="dash", line_color=theme.RED, line_width=1)
                fig.update_yaxes(rangemode="tozero", title_text=method_name)
                st.plotly_chart(theme.time_axis(theme.style_fig(fig, 260), start, end, freq), width="stretch")
        skipped_feats = {k: v for k, v in skipped.items() if k != md.PRED}
        if skipped_feats:
            with st.expander(f"Not compared ({len(skipped_feats)})"):
                st.dataframe(pd.DataFrame(list(skipped_feats.items()), columns=["feature", "reason"]),
                             hide_index=True, width="stretch")
        if drift is not None:
            theme.evidently_report(drift["html"], K + "drift", f"{model_id}_drift.html")


def drift_tab():
    t = st.columns([0.55, 1.2, 1.45, 2.0, 0.85, 1.45, 2.4, 0.45], vertical_alignment="center")
    toolbar_label(t[0], "Drift of")
    with t[1]:
        env = env_select(K + "drift_env")
    with t[2]:
        version = version_select(data.env(env), K + "drift_version")
    env_df = md.filter_version(data.env(env), version)
    with t[3]:
        start, end = date_range(env_df, K + f"drift_range7_{env}")
    toolbar_label(t[4], "Compared To")
    with t[5], st.container(key="compare_to"):
        compare = st.selectbox("Compared To", ["Model Baseline", "Custom Baseline"], key=K + "drift_cmp",
                               label_visibility="collapsed")
    with t[6]:
        if compare == "Model Baseline":
            baseline = model.get("baseline")
            st.markdown(f'<div class="az-box" style="margin:0">{theme.esc(md.baseline_label(baseline))}</div>',
                        unsafe_allow_html=True)
        else:
            baseline = custom_baseline_popover(K + "cb_")
    with t[7]:
        model_baseline_popover()

    m = st.columns([1.5, 0.75, 1.3, 1.1, 5], vertical_alignment="center")
    method_name = m[0].selectbox("Metric", list(DRIFT_METHODS), key=K + "drift_method", label_visibility="collapsed",
                                 format_func=lambda x: f"Metric:  {x}")
    method = DRIFT_METHODS[method_name]
    toolbar_label(m[1], "Threshold ≥")
    threshold = m[2].number_input("Drift threshold", min_value=0.0, value=monitors.PSI_THRESHOLD, step=0.01,
                                  format="%.4f", key=K + "drift_thr", label_visibility="collapsed",
                                  help="Drift threshold: the red line on the charts. Drift Breakdown only lists "
                                       "features at or above it.")
    with m[3]:
        filters = filter_controls(env_df)
    filter_chips()

    cur_all = md.apply_filters(env_df, filters)
    cur_range = md.apply_filters(env_df, filters, start, end)
    current_start = cur_range[md.TS].min() if len(cur_range) and cur_range[md.TS].notna().any() else pd.Timestamp(start)
    ref, desc = md.baseline_frame(data, baseline, current_start=current_start)
    ref = md.apply_filters(md.filter_version(ref, version), filters)
    st.markdown(f'<div class="az-muted">Drift threshold {threshold:g} &nbsp;·&nbsp; Baseline: {theme.esc(desc)} · '
                f'{len(ref):,} rows &nbsp;|&nbsp; {env.title()} {start:%b %d} – {end:%b %d} · {len(cur_range):,} rows</div>',
                unsafe_allow_html=True)
    if ref.empty or cur_range.empty:
        theme.empty_state("No drift to compute", "Both the baseline and the selected time range need data. "
                          "Change Compared To, the Model Baseline (gear icon) or the time range.")
        return

    with st.container(border=True):
        h = st.columns([3.2, 1.7, 1.6, 0.9])
        h[0].markdown("**Prediction Drift Over Time**", help="Each point is the drift of the evaluation window ending "
                      "at that bucket, compared with the baseline. Click a point or bar to move the evaluation window.")
        perf_options = ["None"] + md.PERFORMANCE_METRICS
        perf_default = "Macro Recall" if md.compute_metric(cur_range, "Macro Recall") is not None else "None"
        perf_metric = h[1].selectbox("Performance Metric", perf_options, index=perf_options.index(perf_default),
                                     key=K + "drift_perf", label_visibility="collapsed",
                                     format_func=lambda x: f"Performance Metric:  {x}")
        window_name = h[2].selectbox("Evaluation Window", list(EVAL_WINDOWS), index=1, key=K + "drift_window",
                                     label_visibility="collapsed", format_func=lambda x: f"Evaluation Window:  {x}")
        gran = h[3].selectbox("Granularity", ["hour", "day", "week"], index=1, key=K + "drift_gran",
                              label_visibility="collapsed")
        freq = md.GRANULARITY[gran]
        window = EVAL_WINDOWS[window_name]
        ends = bucket_ends(start, end, freq)
        hist = monitors.cached_rolling_drift(ref, cur_all, md.PRED, False, md.TS, ends, window, method)
        hist = hist.assign(volume=[int(((cur_range[md.TS] >= e - STEP[freq]) & (cur_range[md.TS] < e)).sum())
                                   for e in ends])

        state_key = K + f"eval_end_{start}_{end}_{freq}"
        eval_end = pd.Timestamp(st.session_state.get(state_key, str(ends[-1])))
        if eval_end not in ends:
            eval_end = ends[-1]
        perf = md.time_series(cur_range, perf_metric, freq) if perf_metric != "None" else None
        fig = drift_over_time_fig(hist, freq, window_name, eval_end, threshold, method_name, perf, perf_metric, start, end)
        c1, c2 = st.columns([6, 1])
        event = c1.plotly_chart(fig, width="stretch", key=K + f"drift_chart_{freq}", on_select="rerun",
                                selection_mode="points")
        points = (event or {}).get("selection", {}).get("points", []) if event else []
        if points and points[0].get("curve_number", 0) in (0, 1):
            picked = ends[min(int(points[0]["point_index"]), len(ends) - 1)]
            if picked != eval_end:
                st.session_state[state_key] = str(picked)
                st.rerun()
        eval_cur = cur_all[(cur_all[md.TS] > eval_end - window) & (cur_all[md.TS] <= eval_end)]
        value = monitors.cached_value_drift(ref, eval_cur, md.PRED, False, method)
        c2.markdown(theme.stat(f"Prediction {method_name}", "No data" if value is None else f"{value:.4f}",
                               f"window ending {eval_end:%b %d %H:%M}"), unsafe_allow_html=True)
        if value is not None:
            c2.markdown(theme.status_pill("Triggered" if value >= threshold else "Healthy"), unsafe_allow_html=True)
        if perf is not None and not perf["value"].notna().any():
            c1.caption(f"{perf_metric} needs predictions joined to actuals in the selected range.")

    with st.container(border=True):
        c1, c2 = st.columns([5, 1.4])
        c1.markdown(f"**Distribution Comparison** on {eval_end:%m/%d/%Y %I:%M %p} "
                    f'<span class="az-muted">· {window_name} evaluation window, {len(eval_cur):,} predictions</span>',
                    unsafe_allow_html=True)
        drift_mons = [c for c in model.get("custom_monitors", []) if monitors.is_drift_monitor(c)]
        managed = model.get("managed_monitors", {}).get("drift")
        c2.markdown(f'<div class="az-muted" style="text-align:right">'
                    f'{"Managed drift monitors on" if managed else "No Managed Monitors Exist"}'
                    f'{f" · {len(drift_mons)} custom" if drift_mons else ""}</div>', unsafe_allow_html=True)
        if eval_cur.empty:
            theme.empty_state("No predictions in the evaluation window", "Click another point on the chart above.")
        else:
            st.plotly_chart(distribution_fig(md.PRED, ref, eval_cur, False, 300), width="stretch")

    if len(eval_cur):
        drift_breakdown(ref, eval_cur, cur_all, method, method_name, threshold, ends, window, freq, start, end, eval_end)


# =========================================================================== Monitor
@st.dialog("New Monitor")
def new_monitor_dialog():
    category = st.selectbox("Type", ["Performance", "Data Quality"])
    metrics = {"Performance": md.ALL_METRICS, "Data Quality": ["Percent Empty", "New Values", "Percent With Actuals"]}[category]
    metric = st.selectbox("Metric", metrics)
    dim = st.selectbox("Dimension", data.features + [md.PRED], format_func=label) if metric in ("Percent Empty", "New Values") else None
    op = st.radio("Trigger when value is", [">", "<"], horizontal=True, format_func={">": "above", "<": "below"}.get)
    thr = st.number_input("Threshold", value=0.7, step=0.05, format="%.4f")
    name = st.text_input("Monitor name", value=f"{metric}{' · ' + label(dim) if dim else ''}")
    if st.button("Create monitor", type="primary"):
        custom = model.get("custom_monitors", []) + [
            {"name": name, "category": category, "metric": metric, "dimension": dim, "operator": op, "threshold": thr}]
        registry.update_model(model_id, custom_monitors=custom)
        st.rerun()


def open_monitor(monitor: str | None):
    if monitor is None:
        st.query_params.pop("monitor", None)
    else:
        st.query_params["tab"] = "Monitor"
        st.query_params["monitor"] = monitor
    st.rerun()


def custom_drift_table(mon: pd.DataFrame):
    customs = [c for c in model.get("custom_monitors", []) if monitors.is_drift_monitor(c)]
    with st.container(border=True):
        c1, c2 = st.columns([6, 1.4])
        c1.markdown("**Custom Drift Monitors**")
        if c2.button("New Drift Monitor", icon=":material/add:", type="primary", width="stretch", key=K + "new_drift"):
            st.session_state.pop(K + "new_mon", None)
            open_monitor("new")
        if not customs:
            theme.empty_state("No custom drift monitors",
                              "Create one to alert when prediction or feature drift crosses your own threshold.")
            return
        by_id = mon.set_index("monitor_id") if len(mon) and "monitor_id" in mon else pd.DataFrame()
        rows = []
        for c in customs:
            r = by_id.loc[c["id"]] if c["id"] in by_id.index else None
            status = r["status"] if r is not None else "No Data"
            value = r["value"] if r is not None else None
            base = "Model Baseline" if c["baseline"].get("type") == "model" else md.baseline_label(c["baseline"])
            link = f'<a href="model?id={theme.esc(model_id)}&tab=Monitor&monitor={theme.esc(c["id"])}" target="_self">{theme.esc(c["name"])}</a>'
            cells = [theme.status_pill(status), link, theme.esc(dim_label(c["dimension"])), theme.esc(c["metric"]),
                     theme.esc(monitors.window_text(c)), theme.esc(base), theme.esc(monitors.threshold_text(c)),
                     "—" if value is None or pd.isna(value) else f"{value:.5g}",
                     theme.esc(c.get("version", "All versions").replace("All versions", "all versions"))]
            rows.append("<tr>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
        head = ["Status", "Monitor Name", "Monitoring", "Metric", "Primary Dataset", "Baseline", "Threshold",
                "Current Value", "Version"]
        st.markdown(f'<table class="az-table"><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead>'
                    f'<tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)


def monitor_tab():
    if monitor_param:
        monitor_detail(monitor_param)
        return
    mon = monitors.evaluate(model)
    counts = mon["status"].value_counts() if len(mon) else pd.Series(dtype=int)
    c = st.columns([1, 1, 1, 1, 2, 1.3])
    for col, s in zip(c[:4], ["Triggered", "No Data", "Healthy", "Muted"]):
        col.markdown(theme.stat(s, str(int(counts.get(s, 0))), "monitors"), unsafe_allow_html=True)
    if c[5].button("New Monitor", icon=":material/add:", width="stretch"):
        new_monitor_dialog()

    custom_drift_table(mon)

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
        st.caption("Evaluated on the latest {} days of available production data{} against the Model Baseline ({}). "
                   "Thresholds: accuracy < {}, PSI > {}, % empty > 0, new values > 0, actuals coverage < {:.0%}."
                   .format(monitors.EVALUATION_DAYS, f" (ending {ext[1]:%Y-%m-%d %H:%M})" if ext else "",
                           md.baseline_label(model.get("baseline")), monitors.ACCURACY_THRESHOLD,
                           monitors.PSI_THRESHOLD, monitors.COVERAGE_THRESHOLD))

    cat = st.segmented_control("Type", ["All", "Performance", "Drift", "Data Quality"], default="All", key=K + "mon_cat") or "All"
    view = mon if cat == "All" else mon[mon["category"] == cat]
    theme.monitor_table(view)
    legacy = [c for c in model.get("custom_monitors", []) if not monitors.is_drift_monitor(c)]
    if legacy:
        with st.expander("Manage other custom monitors"):
            name = st.selectbox("Custom monitor", [c["name"] for c in legacy])
            if st.button("Delete monitor", type="secondary"):
                registry.update_model(model_id, custom_monitors=[c for c in model.get("custom_monitors", [])
                                                                 if monitors.is_drift_monitor(c) or c["name"] != name])
                st.rerun()


def section(number: int, text: str) -> str:
    return f":blue-badge[{number}] &nbsp;{text}"


def inline(ratio: list[float], *labels: str):
    """Arize-style form row: muted text labels next to collapsed widgets. Returns the widget columns."""
    cols = st.columns(ratio, vertical_alignment="center")
    widget_cols = []
    texts = iter(labels)
    for i, col in enumerate(cols):
        if i % 2 == 0:
            text = next(texts, None)
            if text is not None:
                col.markdown(f'<div class="az-label" style="padding-top:0">{theme.esc(text)}</div>', unsafe_allow_html=True)
            else:
                widget_cols.append(col)
        else:
            widget_cols.append(col)
    return widget_cols


def monitor_form(mon: dict, is_new: bool) -> dict:
    p = K + f"m_{mon['id']}_"
    prod = data.env("production")
    hidden = "collapsed"
    with st.expander(section(1, "Define the Metric"), expanded=True):
        versions = ["All versions"] + md.model_versions(prod)
        (c,) = inline([1.3, 1.7], "For model version(s)")
        version = c.selectbox("For model version(s)", versions, key=p + "version", label_visibility=hidden,
                              index=versions.index(mon["version"]) if mon["version"] in versions else 0,
                              format_func=lambda v: "all versions" if v == "All versions" else v)
        dims = [md.PRED] + data.features
        metrics = list(DRIFT_METHODS)
        c1, c2 = inline([0.9, 1.5, 0.8, 1.1], "Monitoring", "for metric")
        dim = c1.selectbox("Monitoring", dims, index=dims.index(mon["dimension"]) if mon["dimension"] in dims else 0,
                           format_func=dim_label, key=p + "dim", label_visibility=hidden)
        metric = c2.selectbox("for metric", metrics, index=metrics.index(mon["metric"]), key=p + "metric",
                              label_visibility=hidden)
    with st.expander(section(2, "Define the Data"), expanded=True):
        st.markdown("*Primary Dataset*")
        units = list(monitors.WINDOW_UNITS)
        c1, c2 = inline([1.3, 0.9, 0.0001, 0.9], "Evaluating the last", "")
        wv = c1.number_input("Evaluating the last", 1, 10_000, int(mon["window_value"]), key=p + "wv",
                             label_visibility=hidden)
        wu = c2.selectbox("Unit", units, index=units.index(mon["window_unit"]), key=p + "wu", label_visibility=hidden)
        c1, c2 = inline([1.3, 0.9, 0.0001, 0.9], "delayed by", "")
        delay = c1.number_input("delayed by (hours)", 0, 100_000, int(mon["delay_hours"]), key=p + "delay",
                                label_visibility=hidden)
        c2.markdown('<div class="az-label" style="padding-top:0">hours</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="az-sentence">Evaluating the last <b>{wv} {wu}</b> of production data &nbsp; '
                    f'delayed by <b>{delay} hours</b></div>', unsafe_allow_html=True)
        st.markdown("*Baseline Dataset*")
        kinds = ["Model Baseline", "Custom Baseline"]
        (c,) = inline([1.3, 1.7], "Compare against")
        kind = c.selectbox("Compare against", kinds, key=p + "cmp", label_visibility=hidden,
                           index=0 if mon["baseline"].get("type") == "model" else 1)
        if kind == "Model Baseline":
            baseline = {"type": "model"}
            st.markdown(f'<div class="az-box">{theme.esc(md.baseline_sentence(model.get("baseline")))}</div>',
                        unsafe_allow_html=True)
        else:
            old = mon["baseline"] if mon["baseline"].get("type") == "custom" else {}
            envs = registry.ENVIRONMENTS
            benv = st.selectbox("Baseline environment", envs, format_func=str.title, key=p + "benv",
                                index=envs.index(old.get("env", "production")))
            ext = md.time_extent(data.env(benv))
            if ext is None:
                st.warning(f"No {benv} data is registered for this model.")
                baseline = {"type": "custom", "env": benv, "start": "1900-01-01", "end": "1900-01-01"}
            else:
                lo, hi = ext[0].date(), ext[1].date()
                default = (date.fromisoformat(old["start"]), date.fromisoformat(old["end"])) if old.get("start") else \
                    (lo, min(hi, lo + timedelta(days=13)))
                rng = st.date_input("Baseline range", value=default, format="MM/DD/YYYY", key=p + f"brange_{benv}")
                s, e = (rng[0], rng[1]) if isinstance(rng, (tuple, list)) and len(rng) == 2 else (default[0], default[1])
                baseline = {"type": "custom", "env": benv, "start": str(s), "end": str(e)}
    with st.expander(section(3, "Define the Alerting"), expanded=True):
        ttype = st.segmented_control("Threshold type", ["Single", "Range"], key=p + "ttype", width="stretch",
                                     default="Range" if mon["threshold_type"] == "range" else "Single",
                                     help="Single: alert when the value crosses one threshold. "
                                          "Range: alert when the value leaves the range.") or "Single"
        st.selectbox("Threshold type", ["Manual Threshold"], key=p + "tmethod",
                     help="Thresholds are set manually; automatic (dynamic) thresholds are not available here.")
        ops = list(monitors.OPERATORS)
        op, thr, lower, upper = mon["operator"], float(mon["threshold"]), float(mon["lower"]), float(mon["upper"])
        if ttype == "Single":
            c1, c2 = st.columns([1, 3.2], gap="small")
            op = c1.selectbox("Operator", ops, index=ops.index(op), key=p + "op", label_visibility=hidden)
            thr = c2.number_input("Threshold", value=thr, min_value=0.0, step=0.01, format="%.5f", key=p + "thr",
                                  label_visibility=hidden)
            st.caption(f"Alert when {metric} is {monitors.OPERATORS[op]} {thr:g}.")
        else:
            c1, c2 = inline([0.0001, 1.5, 0.35, 1.5], "", "to")
            lower = c1.number_input("Lower bound", value=lower, min_value=0.0, step=0.01, format="%.5f", key=p + "lo",
                                    label_visibility=hidden)
            upper = c2.number_input("Upper bound", value=upper, min_value=0.0, step=0.01, format="%.5f", key=p + "hi",
                                    label_visibility=hidden)
            st.caption(f"Alert when {metric} is below {lower:g} or above {upper:g}.")
        min_volume = int(mon.get("min_volume", 1))
        adv_key = p + "adv_open"
        open_ = st.session_state.get(adv_key, False)
        if st.button("Advanced", type="tertiary", key=p + "adv",
                     icon=":material/expand_less:" if open_ else ":material/expand_more:", icon_position="right"):
            st.session_state[adv_key] = open_ = not open_
        if open_:
            min_volume = st.number_input("Minimum predictions in the window to evaluate", 1, 10_000_000, min_volume,
                                         key=p + "minvol",
                                         help="With fewer predictions in the primary window the monitor shows No Data.")
    with st.expander(section(4, "Define the Notification"), expanded=True):
        name = st.text_input("Monitor Name", value=mon["name"], key=p + "name", placeholder="e.g. prediction-drift-psi")
        st.selectbox("Send Notifications to", ["No notification channel"], disabled=True, key=p + "notify")
        st.markdown('<div class="az-muted"><b style="color:#E4E4E7">Configure alerting services:</b> opsgenie, '
                    'pagerduty, slack, and webhook are not connected in this local app; status is shown on the '
                    'Monitor tab and the Monitors page.</div>', unsafe_allow_html=True)
        notes = st.text_area("Notes", value=mon.get("notes", ""), key=p + "notes",
                             placeholder="Add custom notes about this monitor here")

    cfg = {**mon, "version": version, "dimension": dim, "metric": metric, "window_value": int(wv), "window_unit": wu,
           "delay_hours": int(delay), "baseline": baseline, "threshold_type": ttype.lower(), "operator": op,
           "threshold": float(thr), "lower": float(lower), "upper": float(upper), "min_volume": int(min_volume),
           "name": name.strip(), "notes": notes}
    errors = []
    if not cfg["name"]:
        errors.append("Give the monitor a name.")
    if any(c.get("name") == cfg["name"] and c.get("id") != cfg["id"] for c in model.get("custom_monitors", [])):
        errors.append("Another monitor already uses this name.")
    if cfg["threshold_type"] == "range" and cfg["lower"] >= cfg["upper"]:
        errors.append("The lower bound must be below the upper bound.")
    for e in errors:
        st.caption(f":red[{e}]")
    if st.button("Create Monitor" if is_new else "Save Changes", type="primary", width="stretch",
                 disabled=bool(errors), key=p + "save"):
        if is_new:
            monitors.save_custom_monitor(model, cfg, "Created")
            st.session_state.pop(K + "new_mon", None)
            open_monitor(cfg["id"])
        changes = monitors.audit_changes(mon, cfg)
        if changes:
            monitors.save_custom_monitor(model, cfg, "Updated", changes)
        st.rerun()
    return cfg


def audit_log(mon: dict):
    log = list(reversed(mon.get("audit_log", [])))
    if not log:
        theme.empty_state("No audit entries", "Changes appear here after the monitor is created.")
        return
    for entry in log:
        st.markdown(f"**{entry['action']}** · <span class='az-muted'>{theme.esc(entry['at'])}</span>",
                    unsafe_allow_html=True)
        for ch in entry.get("changes", []):
            st.caption(ch)


def monitor_history_fig(hist: pd.DataFrame, cfg: dict):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=hist["end"], y=hist["volume"], name="Volume", marker_color=theme.TRAFFIC, opacity=0.5, secondary_y=False)
    fig.add_scatter(x=hist["end"], y=hist["drift"], name=cfg["metric"], mode="lines+markers", secondary_y=True,
                    line=dict(color=theme.SERIES_A, width=2), marker=dict(size=6))
    alerts = hist[hist["status"] == "Triggered"]
    if len(alerts):
        fig.add_scatter(x=alerts["end"], y=alerts["drift"], name="Triggered", mode="markers", secondary_y=True,
                        marker=dict(color=theme.RED, size=10, symbol="diamond"))
    if cfg["threshold_type"] == "range":
        fig.add_hrect(y0=cfg["lower"], y1=cfg["upper"], fillcolor=theme.GREEN, opacity=0.08, line_width=0, secondary_y=True)
        for y in (cfg["lower"], cfg["upper"]):
            fig.add_hline(y=y, line_dash="dash", line_color=theme.RED, line_width=1, secondary_y=True)
    else:
        fig.add_hline(y=cfg["threshold"], line_dash="dash", line_color=theme.RED, line_width=1, secondary_y=True,
                      annotation_text=f"{cfg['operator']} {cfg['threshold']:g}", annotation_font_color=theme.RED)
    fig.update_yaxes(title_text="Volume", secondary_y=False, showgrid=False, side="right")
    fig.update_yaxes(title_text=cfg["metric"], secondary_y=True, rangemode="tozero", side="left", showgrid=True,
                     gridcolor="#1F1F25")
    fig.update_traces(width=86_400_000 * 0.7, selector=dict(type="bar"))
    return theme.style_fig(fig, 320)


def monitor_detail(monitor: str):
    customs = model.get("custom_monitors", [])
    existing = next((c for c in customs if c.get("id") == monitor), None)
    if monitor != "new" and existing is None:
        theme.empty_state("Monitor not found", "It may have been deleted.")
        if st.button("Back to monitors", icon=":material/arrow_back:"):
            open_monitor(None)
        return
    is_new = existing is None
    mon = existing or st.session_state.setdefault(K + "new_mon", monitors.new_drift_monitor())
    theme.breadcrumb([("ML Models", "models"), (model["name"], f"model?id={model_id}&tab=Monitor"),
                      ("Monitors", f"model?id={model_id}&tab=Monitor"), (mon["name"] or "New Drift Monitor", None)])
    h = st.columns([6, 1.1, 1.1, 1.3], vertical_alignment="center")
    with h[0]:
        theme.title(mon["name"] or "New Drift Monitor", ["Custom"])
        st.markdown(f'<div class="az-muted">Category &nbsp;<b>Drift Monitor</b> &nbsp;·&nbsp; Model &nbsp;'
                    f'<a href="model?id={theme.esc(model_id)}&tab=Drift" target="_self">{theme.esc(model["name"])}</a></div>',
                    unsafe_allow_html=True)
    if not is_new:
        muted = h[1].toggle("Mute Monitor", value=bool(mon.get("muted")), key=K + f"mute_{mon['id']}")
        if muted != bool(mon.get("muted")):
            monitors.save_custom_monitor(model, {**mon, "muted": muted}, "Muted" if muted else "Unmuted")
            st.rerun()
        with h[2].popover("Delete", icon=":material/delete:", width="stretch"):
            st.markdown(f"Delete **{mon['name']}**?")
            if st.button("Delete monitor", type="primary", key=K + f"del_{mon['id']}"):
                monitors.delete_custom_monitor(model, mon["id"])
                open_monitor(None)
    if h[3].button("All monitors", icon=":material/arrow_back:", width="stretch", key=K + "mon_back"):
        st.session_state.pop(K + "new_mon", None)
        open_monitor(None)

    left, right = st.columns([1.75, 1.25])
    with right.container(border=True, key="mon_panel"):
        st.markdown('<div class="az-panel-title">⊟ &nbsp;Custom Drift Monitor Details</div>', unsafe_allow_html=True)
        with st.container(key="panel_tabs"):
            view = st.radio("Panel", ["Monitor Details", "Audit Log"], horizontal=True, label_visibility="collapsed",
                            key=K + f"panel_{mon['id']}")
        if view == "Audit Log":
            audit_log(mon)
            cfg = mon
        else:
            cfg = monitor_form(mon, is_new)

    with left:
        res = monitors.drift_monitor_value(data, model, cfg)
        with st.container(border=True):
            c1, c2, c3 = st.columns([2.4, 2.6, 1.3])
            mode = c2.segmented_control("History", ["Alert History", "Real Time Data"], default="Alert History",
                                        key=K + f"hist_mode_{cfg['id']}", label_visibility="collapsed") or "Alert History"
            hist = monitors.drift_monitor_history(data, model, cfg,
                                                  window=pd.Timedelta(days=1) if mode == "Real Time Data" else None)
            span = (f"{hist['end'].min():%b %d} – {hist['end'].max():%b %d}" if len(hist) else "No history")
            note = ("one evaluation per day over the monitor window" if mode == "Alert History"
                    else "drift of each day's data on its own")
            c1.markdown(f"**{cfg['metric']}** &nbsp;<span class='az-chip'>🕒 {span}</span><br>"
                        f"<span class='az-muted'>{note}</span>", unsafe_allow_html=True)
            status = monitors.drift_monitor_status(cfg, res["value"], res["volume"])
            c3.markdown(theme.stat("Current value", "No data" if res["value"] is None else f"{res['value']:.5f}",
                                   f"{res['volume']:,} predictions"), unsafe_allow_html=True)
            c3.markdown(theme.status_pill(status), unsafe_allow_html=True)
            if hist.empty or hist["drift"].isna().all():
                theme.empty_state("No metric history data to display",
                                  "The primary window or the baseline has no data. Check the baseline and the window.")
            else:
                st.plotly_chart(monitor_history_fig(hist, cfg), width="stretch", key=K + f"mon_chart_{cfg['id']}")
            if res["end"] is not None:
                st.caption(f"Primary: production {res['start']:%b %d %H:%M} – {res['end']:%b %d %H:%M} "
                           f"({monitors.window_text(cfg)}, measured back from the latest production timestamp) · "
                           f"Baseline: {res['baseline']} · {res['baseline_rows']:,} rows")
        with st.container(border=True):
            st.markdown("**Distribution Comparison** <span class='az-muted'>on latest data</span>", unsafe_allow_html=True)
            ref, prod, _ = monitors.monitor_frames(data, model, cfg, current_start=res["start"])
            cur = prod[(prod[md.TS] > res["start"]) & (prod[md.TS] <= res["end"])] if res["end"] is not None else prod.iloc[0:0]
            if ref.empty or cur.empty or cfg["dimension"] not in cur:
                theme.empty_state("No Data", "The primary window or the baseline has no rows.")
            else:
                st.plotly_chart(distribution_fig(cfg["dimension"], ref, cur, cfg["dimension"] in data.numerical, 300),
                                width="stretch", key=K + f"mon_dist_{cfg['id']}")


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
