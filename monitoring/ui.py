"""Presentation helpers: CSS, KPI cards, badges and Evidently report embedding."""
from __future__ import annotations

import html as html_lib

import streamlit as st
import streamlit.components.v1 as components

PRIMARY = "#6F4CFF"
REFERENCE = "#A0A8B8"
CURRENT = "#6F4CFF"
ACTUAL = "#12B76A"
SEVERITY_COLORS = {
    "CRITICAL": ("#FEE4E2", "#B42318"),
    "WARNING": ("#FEF0C7", "#B54708"),
    "INFO": ("#E0EAFF", "#3538CD"),
    "OK": ("#D1FADF", "#027A48"),
    "PASS": ("#D1FADF", "#027A48"),
    "FAIL": ("#FEE4E2", "#B42318"),
}

CSS = f"""
<style>
.block-container {{ padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1500px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.mm-header {{ display:flex; align-items:center; justify-content:space-between; margin-bottom: 0.6rem; }}
.mm-title {{ font-size: 1.55rem; font-weight: 700; color: #101828; margin: 0; }}
.mm-subtitle {{ color: #667085; font-size: 0.88rem; margin-top: 2px; }}
.mm-pill {{ display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.74rem;
           font-weight: 600; margin-right: 6px; }}
.mm-card {{ background: #FFFFFF; border: 1px solid #EAECF0; border-radius: 12px; padding: 14px 16px;
           box-shadow: 0 1px 2px rgba(16,24,40,0.05); height: 100%; }}
.mm-card .label {{ color: #667085; font-size: 0.76rem; font-weight: 600; text-transform: uppercase;
                  letter-spacing: 0.04em; }}
.mm-card .value {{ color: #101828; font-size: 1.65rem; font-weight: 700; margin-top: 4px; line-height: 1.2; }}
.mm-card .sub {{ color: #667085; font-size: 0.78rem; margin-top: 4px; }}
.mm-card.tone-bad {{ border-left: 4px solid #F04438; }}
.mm-card.tone-warn {{ border-left: 4px solid #F79009; }}
.mm-card.tone-good {{ border-left: 4px solid #12B76A; }}
.mm-card.tone-neutral {{ border-left: 4px solid {PRIMARY}; }}
.mm-card.tone-muted {{ border-left: 4px solid #D0D5DD; }}
.mm-alert {{ border: 1px solid #EAECF0; border-radius: 10px; padding: 10px 14px; margin-bottom: 8px;
            background: #FFFFFF; }}
.mm-alert .meta {{ color: #667085; font-size: 0.76rem; margin-left: 6px; }}
.mm-alert .title {{ font-weight: 600; color: #101828; }}
.mm-alert .detail {{ color: #475467; font-size: 0.85rem; margin-top: 4px; }}
.mm-note {{ background: #F9FAFB; border: 1px solid #EAECF0; border-radius: 10px; padding: 10px 14px;
           color: #344054; font-size: 0.86rem; margin: 4px 0 12px 0; }}
div[data-testid="stTabs"] button p {{ font-weight: 600; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def pill(text: str, severity: str) -> str:
    bg, fg = SEVERITY_COLORS.get(severity, ("#F2F4F7", "#344054"))
    return f'<span class="mm-pill" style="background:{bg};color:{fg}">{html_lib.escape(text)}</span>'


def header(title: str, subtitle: str, pills: list[tuple[str, str]]) -> None:
    pills_html = "".join(pill(t, s) for t, s in pills)
    st.markdown(
        f'<div class="mm-header"><div><p class="mm-title">{html_lib.escape(title)}</p>'
        f'<div class="mm-subtitle">{subtitle}</div></div><div>{pills_html}</div></div>',
        unsafe_allow_html=True,
    )


def kpi_row(cards: list[dict]) -> None:
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        sub = f'<div class="sub">{card["sub"]}</div>' if card.get("sub") else ""
        col.markdown(
            f'<div class="mm-card tone-{card.get("tone", "neutral")}"><div class="label">{card["label"]}</div>'
            f'<div class="value">{card["value"]}</div>{sub}</div>',
            unsafe_allow_html=True,
        )
    st.write("")


def note(text: str) -> None:
    st.markdown(f'<div class="mm-note">{text}</div>', unsafe_allow_html=True)


def md_code(text: str) -> str:
    """Render `backtick` spans inside custom HTML blocks."""
    parts = html_lib.escape(text).split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


def alert_card(severity: str, monitor: str, title: str, detail: str) -> None:
    st.markdown(
        f'<div class="mm-alert">{pill(severity, severity)}<span class="title">{html_lib.escape(title)}</span>'
        f'<span class="meta">{html_lib.escape(monitor)}</span><div class="detail">{md_code(detail)}</div></div>',
        unsafe_allow_html=True,
    )


def status_style(value):
    bg, fg = SEVERITY_COLORS.get(str(value), (None, None))
    return f"background-color:{bg};color:{fg};font-weight:600" if bg else ""


def evidently_report(html: str, key: str, file_name: str) -> None:
    """Embed the native Evidently HTML report on demand (reports are several MB)."""
    c1, c2 = st.columns([3, 1])
    show = c1.toggle("Show full Evidently report", key=f"show_{key}")
    c2.download_button("Download HTML", html, file_name=file_name, mime="text/html", key=f"dl_{key}")
    if show:
        components.html(html, height=1000, scrolling=True)


def style_fig(fig, height: int = 340):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=72, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=12, color="#344054"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title=None),
        title=dict(font=dict(size=14), y=0.97, yanchor="top"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#EAECF0")
    fig.update_yaxes(gridcolor="#F2F4F7", zeroline=False)
    return fig
