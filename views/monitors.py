import pandas as pd
import streamlit as st

from monitoring import registry, theme
from monitoring import model_data as md
from monitoring import monitors

theme.breadcrumb([("Monitors", None)])
models = registry.list_models()
mon = pd.concat([monitors.evaluate(m) for m in models] or [pd.DataFrame()], ignore_index=True)
if mon.empty:
    theme.empty_state("No monitors", "Register a model to get managed monitors.")
    st.stop()

counts = mon["status"].value_counts()
cols = st.columns([1, 1, 1, 4])
for col, s in zip(cols, ["Triggered", "No Data", "Healthy"]):
    with col.container(border=True):
        st.markdown(theme.stat(s, str(int(counts.get(s, 0))), "monitors"), unsafe_allow_html=True)

f1, f2, f3, _ = st.columns([1.5, 1.5, 2, 3])
status = f1.multiselect("Status", ["Triggered", "No Data", "Healthy"], default=["Triggered", "No Data", "Healthy"])
category = f2.multiselect("Type", ["Performance", "Drift", "Data Quality"], default=["Performance", "Drift", "Data Quality"])
search = f3.text_input("Search", placeholder="Search monitors", icon=":material/search:")
view = mon[mon["status"].isin(status) & mon["category"].isin(category)]
if search:
    view = view[view["name"].str.contains(search, case=False) | view["model_name"].str.contains(search, case=False)]
theme.monitor_table(view, with_model=True, display=md.DISPLAY)
st.caption(f"{len(view)} of {len(mon)} monitors · evaluated on the latest {monitors.EVALUATION_DAYS} days of "
           "available production data per model.")
st.download_button("Export CSV", view.to_csv(index=False), "monitors.csv", "text/csv")
