"""Dark, Arize-style presentation layer: CSS, HTML helpers and Plotly styling."""
from __future__ import annotations

import html as html_lib

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from plotly.colors import sample_colorscale

BG = "#0E0E11"
PANEL = "#151519"
PANEL_2 = "#1C1C22"
BORDER = "#26262D"
TEXT = "#E4E4E7"
MUTED = "#8B8B96"
SERIES_A = "#22C4DD"
SERIES_B = "#B37FEB"
GREEN = "#22C55E"
RED = "#EF4444"
AMBER = "#F59E0B"
ENV_COLORS = {"production": SERIES_A, "training": "#B37FEB", "validation": "#F59E0B"}
STATUS_COLORS = {
    "Triggered": ("#3B1416", "#F87171"),
    "Healthy": ("#0F2A1B", "#4ADE80"),
    "No Data": ("#232329", "#A1A1AA"),
    "Muted": ("#1E1B2E", "#A78BFA"),
}
ORANGE = "#F97316"
TRAFFIC = "#52525B"
HEAT_SCALE = [[0, "#7F1D1D"], [0.3, "#DC2626"], [0.6, "#F97316"], [0.85, "#FACC15"], [1, "#FEF3C7"]]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea, select {{ font-family: 'Inter', sans-serif; }}
[data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] {{ display: none; }}
header[data-testid="stHeader"] {{ background: {BG}; height: 2.4rem; }}
.block-container {{ padding: 2.6rem 1.6rem 3rem 1.6rem; max-width: 100%; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a span {{ font-size: 0.84rem; }}
section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {{ font-size: 0.74rem; color: {MUTED}; }}
h1, h2, h3, h4, h5 {{ color: {TEXT}; letter-spacing: -0.01em; }}
p, li, label, span {{ font-size: 0.86rem; }}

.az-breadcrumb {{ color: {MUTED}; font-size: 0.8rem; margin-bottom: 4px; }}
.az-breadcrumb a {{ color: {MUTED}; text-decoration: none; }}
.az-breadcrumb a:hover {{ color: {TEXT}; }}
.az-title {{ display: flex; align-items: center; gap: 10px; font-size: 1.35rem; font-weight: 600; color: {TEXT}; margin: 2px 0 6px 0; }}
.az-chip {{ border: 1px solid {BORDER}; background: {PANEL_2}; color: {MUTED}; border-radius: 6px; padding: 1px 8px;
           font-size: 0.72rem; font-weight: 500; }}
.az-muted {{ color: {MUTED}; font-size: 0.8rem; }}

.st-key-model_tabs div[role="radiogroup"] {{ gap: 1.4rem; border-bottom: 1px solid {BORDER}; padding-bottom: 0; }}
.st-key-model_tabs div[role="radiogroup"] label {{ padding: 0 0 8px 0; margin: 0; border-bottom: 2px solid transparent; cursor: pointer; }}
.st-key-model_tabs div[role="radiogroup"] label > div:first-child {{ display: none; }}
.st-key-model_tabs div[role="radiogroup"] label p {{ color: {MUTED}; font-weight: 500; font-size: 0.88rem; }}
.st-key-model_tabs div[role="radiogroup"] label:has(input:checked) {{ border-bottom-color: #60A5FA; }}
.st-key-model_tabs div[role="radiogroup"] label:has(input:checked) p {{ color: {TEXT}; }}

.st-key-subtabs [data-testid="stButtonGroup"] {{ width: 100%; }}
.st-key-subtabs [data-testid="stButtonGroup"] > div {{ width: 100%; display: flex; gap: 0; background: {PANEL}; border-radius: 6px; }}
.st-key-subtabs [data-testid="stButtonGroup"] button {{ flex: 1; border: none; background: transparent; color: {MUTED}; border-radius: 6px; }}
.st-key-subtabs [data-testid="stButtonGroup"] button[kind$="Active"] {{ background: #000; color: {TEXT}; border: 1px solid {BORDER}; }}

.st-key-env_select [data-baseweb="select"] > div {{ border-left: 3px solid {SERIES_A}; }}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {{ background: #FFFFFF; color: #000; border: none; font-weight: 600; }}
.stButton button[kind="primary"]:hover {{ background: #E4E4E7; color: #000; }}

.az-table {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; }}
.az-table th {{ text-align: left; color: {MUTED}; font-weight: 500; padding: 8px 10px; border-bottom: 1px solid {BORDER}; white-space: nowrap; }}
.az-table td {{ color: {TEXT}; padding: 7px 10px; border-bottom: 1px solid {BORDER}; white-space: nowrap; }}
.az-table tr:hover td {{ background: {PANEL_2}; }}
.az-table a {{ color: {TEXT}; text-decoration: none; }}
.az-table a:hover {{ color: #60A5FA; text-decoration: underline; }}
.az-pill {{ display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; }}
.az-empty {{ text-align: center; color: {MUTED}; padding: 40px 10px; }}
.az-empty .t {{ color: {TEXT}; font-weight: 600; font-size: 0.95rem; margin-bottom: 6px; }}
.az-stat .l {{ color: {MUTED}; font-size: 0.76rem; }}
.az-stat .v {{ color: {TEXT}; font-size: 1.5rem; font-weight: 600; }}
.az-stat .s {{ color: {MUTED}; font-size: 0.74rem; }}
.az-heat {{ display: flex; gap: 2px; align-items: flex-end; height: 22px; }}
.az-heat span {{ display: inline-block; width: 12px; height: 18px; border-radius: 2px; }}
.az-slice {{ border-left: 3px solid {RED}; background: {PANEL}; padding: 6px 10px; margin-bottom: 4px; border-radius: 4px;
            display: flex; justify-content: space-between; align-items: center; }}
.az-slice .n {{ color: {TEXT}; font-size: 0.8rem; }}
.az-slice .d {{ color: {MUTED}; font-size: 0.7rem; }}
.az-slice .i {{ color: {RED}; font-weight: 600; font-size: 0.8rem; }}
.az-filter {{ display: inline-block; border: 1px solid {BORDER}; background: {PANEL_2}; border-radius: 6px; padding: 2px 8px;
             margin: 0 6px 6px 0; font-size: 0.76rem; color: {TEXT}; }}
.az-label {{ color: {MUTED}; font-size: 0.8rem; padding-top: 8px; white-space: nowrap; }}
.az-sentence {{ color: {MUTED}; font-size: 0.82rem; font-style: italic; }}
.az-sentence b {{ color: {TEXT}; font-style: normal; }}
.az-box {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 7px 10px; color: {MUTED};
          font-size: 0.8rem; margin: 2px 0 8px 0; }}
.az-badge {{ background: #1D4ED8; color: #DBEAFE; border-radius: 4px; padding: 1px 7px; font-size: 0.7rem; font-weight: 600; }}
.az-bar {{ display: inline-block; height: 8px; border-radius: 2px; background: {ORANGE}; vertical-align: middle; }}
.az-step {{ display: inline-flex; align-items: center; justify-content: center; width: 20px; height: 20px; border-radius: 4px;
           background: #1E3A8A; color: #BFDBFE; font-size: 0.72rem; font-weight: 700; margin-right: 8px; }}
.az-panel-title {{ color: {TEXT}; font-weight: 600; font-size: 0.98rem; margin-bottom: 4px; }}
.st-key-compare_to [data-baseweb="select"] > div {{ border-left: 3px solid {SERIES_B}; }}

.st-key-panel_tabs div[role="radiogroup"] {{ gap: 1.2rem; border-bottom: 1px solid {BORDER}; }}
.st-key-panel_tabs div[role="radiogroup"] label {{ padding: 0 0 8px 0; margin: 0; border-bottom: 2px solid transparent; cursor: pointer; }}
.st-key-panel_tabs div[role="radiogroup"] label > div:first-child {{ display: none; }}
.st-key-panel_tabs div[role="radiogroup"] label p {{ color: {MUTED}; font-weight: 500; }}
.st-key-panel_tabs div[role="radiogroup"] label:has(input:checked) {{ border-bottom-color: #60A5FA; }}
.st-key-panel_tabs div[role="radiogroup"] label:has(input:checked) p {{ color: {TEXT}; }}
.st-key-mon_panel [data-testid="stExpander"] details {{ border: none; border-bottom: 1px solid {BORDER}; border-radius: 0;
    background: transparent; }}
.st-key-mon_panel [data-testid="stExpander"] summary {{ padding-left: 0; }}
.st-key-mon_panel [data-testid="stExpander"] summary p {{ font-size: 0.95rem; font-weight: 600; color: {TEXT}; }}
.st-key-mon_panel .stButton button[kind="tertiary"] {{ padding-left: 0; color: {TEXT}; font-size: 0.8rem; }}
.st-key-primary_nav .stButton button {{ padding: 2px 8px; min-height: 30px; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text) -> str:
    return html_lib.escape(str(text))


def md_code(text: str) -> str:
    parts = esc(text).split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


def breadcrumb(items: list[tuple[str, str | None]]) -> None:
    parts = [f'<a href="{href}" target="_self">{esc(label)}</a>' if href else esc(label) for label, href in items]
    st.markdown(f'<div class="az-breadcrumb">{" &nbsp;›&nbsp; ".join(parts)}</div>', unsafe_allow_html=True)


def title(text: str, chips: list[str] | None = None) -> None:
    chips_html = "".join(f'<span class="az-chip">{esc(c)}</span>' for c in chips or [])
    st.markdown(f'<div class="az-title">{esc(text)}{chips_html}</div>', unsafe_allow_html=True)


def status_pill(status: str) -> str:
    bg, fg = STATUS_COLORS.get(status, (PANEL_2, MUTED))
    return f'<span class="az-pill" style="background:{bg};color:{fg}">{esc(status)}</span>'


def empty_state(heading: str, message: str = "") -> None:
    st.markdown(f'<div class="az-empty"><div class="t">{esc(heading)}</div>{md_code(message)}</div>', unsafe_allow_html=True)


def stat(label: str, value: str, sub: str = "") -> str:
    return f'<div class="az-stat"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div><div class="s">{esc(sub)}</div></div>'


def sparkline(values: list[float], width: int = 54, height: int = 16, color: str = SERIES_A) -> str:
    if not values:
        values = [0, 0]
    hi = max(values) or 1
    step = width / max(len(values) - 1, 1)
    pts = " ".join(f"{i * step:.1f},{height - 2 - (v / hi) * (height - 4):.1f}" for i, v in enumerate(values))
    return (f'<svg width="{width}" height="{height}" style="vertical-align:middle">'
            f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{pts}"/></svg>')


def heat_color(t: float) -> str:
    return sample_colorscale(HEAT_SCALE, [min(max(t, 0.0), 1.0)])[0]


def heat_strip(cells: list[tuple[str, float | None, int]], vmin: float, vmax: float, max_cells: int = 40) -> str:
    """Arize performance heat map strip: one square per slice, colour = metric, height = volume."""
    if not cells:
        return '<div class="az-heat"></div>'
    top_volume = max(v for _, _, v in cells) or 1
    spans = []
    for label, metric, volume in cells[:max_cells]:
        color = "#3F3F46" if metric is None else heat_color((metric - vmin) / (vmax - vmin) if vmax > vmin else 1.0)
        h = 6 + 14 * volume / top_volume
        tip = f"{label}: {'no actuals' if metric is None else f'{metric:.3f}'} · {volume} rows"
        spans.append(f'<span title="{esc(tip)}" style="background:{color};height:{h:.0f}px"></span>')
    more = f'<span class="az-muted" style="width:auto;background:none">+{len(cells) - max_cells}</span>' if len(cells) > max_cells else ""
    return f'<div class="az-heat">{"".join(spans)}{more}</div>'


def monitor_table(view, with_model: bool = False, display: dict | None = None) -> None:
    if view.empty:
        empty_state("No monitors")
        return
    display = display or {"__prediction_label": "prediction label"}
    head = (["Model"] if with_model else []) + ["Status", "Monitor", "Type", "Metric", "Dimension",
                                                 "Current Value", "Threshold", "Details", "Source"]
    rows = []
    for r in view.itertuples():
        missing = r.value is None or r.value != r.value
        val = "—" if missing else (f"{r.value:.0%}" if "Percent" in r.metric else f"{r.value:.4g}")
        cells = ([f'<a href="model?id={esc(r.model_id)}&tab=Monitor" target="_self">{esc(r.model_name)}</a>']
                 if with_model else [])
        mid = getattr(r, "monitor_id", None)
        name = (f'<a href="model?id={esc(r.model_id)}&tab=Monitor&monitor={esc(mid)}" target="_self">{esc(r.name)}</a>'
                if isinstance(mid, str) else esc(r.name))
        cells += [status_pill(r.status), name, esc(r.category), esc(r.metric),
                  esc(display.get(r.dimension, r.dimension)) if r.dimension else "—", val,
                  esc(getattr(r, "threshold_text", "") or f"{r.operator} {r.threshold:g}"),
                  f'<span class="az-muted" style="white-space:normal">{md_code(r.detail)}</span>',
                  "Managed" if r.managed else "Custom"]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    st.markdown(f'<table class="az-table"><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)


FREQ_MS = {"h": 3_600_000, "D": 86_400_000, "W-MON": 7 * 86_400_000}


def time_axis(fig, start, end, freq: str):
    """Pin the x axis to the selected range and size bars to one bucket, so sparse data is not zoomed to µs."""
    width = FREQ_MS.get(freq, 86_400_000) * 0.8
    fig.update_traces(width=width, selector=dict(type="bar"))
    fig.update_xaxes(range=[pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)], type="date")
    return fig


def style_fig(fig, height: int = 300):
    has_title = bool(fig.layout.title.text)
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=8, r=8, t=36 if has_title else 10, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=11, color=MUTED),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0, title=None),
        title=dict(text=fig.layout.title.text or "", font=dict(size=13, color=TEXT), x=0, y=0.98),
        hoverlabel=dict(bgcolor=PANEL_2, bordercolor=BORDER, font=dict(color=TEXT)),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, zeroline=False)
    fig.update_yaxes(gridcolor="#1F1F25", zeroline=False, linecolor=BORDER)
    return fig


def evidently_report(html: str, key: str, file_name: str) -> None:
    c1, c2 = st.columns([4, 1])
    show = c1.toggle("Show Evidently report", key=f"show_{key}")
    c2.download_button("Download HTML", html, file_name=file_name, mime="text/html", key=f"dl_{key}", width="stretch")
    if show:
        components.html(html, height=1000, scrolling=True)
