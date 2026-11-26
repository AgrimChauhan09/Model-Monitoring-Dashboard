"""Arize-style ML observability app built on Evidently. Run with: streamlit run app.py"""
from pathlib import Path

import streamlit as st

from monitoring import theme

ROOT = Path(__file__).parent

st.set_page_config(page_title="Model Monitor", page_icon=":material/monitoring:", layout="wide",
                   initial_sidebar_state="expanded")
theme.inject()
st.logo(str(ROOT / "assets" / "logo.svg"), size="large")

pages = {
    "": [st.Page("views/home.py", title="Home", icon=":material/home:", url_path="home", default=True)],
    "Observability": [
        st.Page("views/models.py", title="ML Models", icon=":material/model_training:", url_path="models"),
        st.Page("views/dashboards.py", title="Dashboards", icon=":material/dashboard:", url_path="dashboards"),
        st.Page("views/monitors.py", title="Monitors", icon=":material/notifications:", url_path="monitors"),
        st.Page("views/model.py", title="Model", icon=":material/insights:", url_path="model", visibility="hidden"),
    ],
    "Workspace": [st.Page("views/settings.py", title="Settings", icon=":material/settings:", url_path="settings")],
}
st.navigation(pages, expanded=True).run()
