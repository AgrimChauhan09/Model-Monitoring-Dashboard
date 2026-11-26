import pandas as pd
import streamlit as st

from monitoring import registry, theme
from monitoring import model_data as md
from monitoring import monitors

theme.breadcrumb([("Home", None)])
theme.title("Welcome back")
st.markdown('<div class="az-muted">Local ML observability powered by Evidently. Everything runs on this machine.</div>',
            unsafe_allow_html=True)
st.write("")

models = registry.list_models()
all_mon = pd.concat([monitors.evaluate(m) for m in models] or [pd.DataFrame(columns=["status"])])
predictions = actuals = 0
latest = None
for m in models:
    data = md.load_model_data(m)
    for e in data.available_envs:
        df = data.env(e)
        predictions += len(df)
        actuals += int(df[md.ACTUAL].notna().sum())
        ext = md.time_extent(df)
        latest = max(latest, ext[1]) if latest is not None and ext else (ext[1] if ext else latest)

cols = st.columns(4)
stats = [("ML Models", str(len(models)), "registered"),
         ("Triggered Monitors", str(int((all_mon["status"] == "Triggered").sum())), f"of {len(all_mon)} monitors"),
         ("Predictions", f"{predictions:,}", f"{actuals:,} with actuals"),
         ("Latest Prediction", f"{latest:%b %d, %Y}" if latest is not None else "—", f"{latest:%H:%M} UTC" if latest is not None else "")]
for col, s in zip(cols, stats):
    with col.container(border=True):
        st.markdown(theme.stat(*s), unsafe_allow_html=True)

c1, c2 = st.columns([2, 1])
with c1.container(border=True):
    st.markdown("**Recently created models**")
    for m in sorted(models, key=lambda m: m["created_at"], reverse=True)[:8]:
        st.markdown(f'<a href="model?id={theme.esc(m["id"])}" target="_self" style="color:#E4E4E7;text-decoration:none">'
                    f'{theme.esc(m["name"])}</a> <span class="az-muted">· {theme.esc(m["type"])}</span>', unsafe_allow_html=True)
    if not models:
        theme.empty_state("No models yet", "Create one from the ML Models page.")
with c2.container(border=True):
    st.markdown("**Quick links**")
    st.page_link("views/models.py", label="ML Models", icon=":material/model_training:")
    st.page_link("views/monitors.py", label="Monitors", icon=":material/notifications:")
    st.page_link("views/dashboards.py", label="Dashboards", icon=":material/dashboard:")
    st.page_link("views/settings.py", label="Settings", icon=":material/settings:")
