import streamlit as st

from monitoring import registry, theme
from monitoring import model_data as md

theme.breadcrumb([("Dashboards", None)])
models = registry.list_models()
if not models:
    theme.empty_state("No dashboards", "Each registered model gets a dashboard.")
    st.stop()

cols = st.columns(3)
for i, m in enumerate(models):
    data = md.load_model_data(m)
    total = sum(len(data.env(e)) for e in data.available_envs)
    with cols[i % 3].container(border=True):
        st.markdown(f'<a href="model?id={theme.esc(m["id"])}&tab=Dashboard" target="_self" '
                    f'style="color:#E4E4E7;font-weight:600;text-decoration:none">{theme.esc(m["name"])} · Model Dashboard</a>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="az-muted">{theme.esc(m["type"])} · {total:,} predictions · '
                    f'{len(data.features)} features</div>', unsafe_allow_html=True)
        st.markdown('<div class="az-muted">Widgets: prediction volume, score per class, label distribution, '
                    'data quality checks, Evidently data summary</div>', unsafe_allow_html=True)
