import evidently
import pandas as pd
import streamlit as st

from monitoring import registry, theme
from monitoring import model_data as md

theme.breadcrumb([("Settings", None)])
theme.title("Settings")

with st.container(border=True):
    st.markdown("**Workspace**")
    st.markdown(f'<div class="az-muted">Registry file: <code>{registry.REGISTRY.relative_to(registry.ROOT).as_posix()}</code> · '
                f'Evidently {evidently.__version__} · Streamlit {st.__version__}</div>', unsafe_allow_html=True)

models = registry.list_models()
if not models:
    st.stop()

with st.container(border=True):
    st.markdown("**Model settings**")
    m = st.selectbox("Model", models, format_func=lambda m: m["name"])
    data = md.load_model_data(m)
    first = next((data.env(e) for e in data.available_envs), pd.DataFrame())
    ts_options = [c for c in first.columns if not c.startswith("__") and first[c].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}").all()] if len(first) else []
    name = st.text_input("Name", value=m["name"])
    tags = st.text_input("Tags (comma separated)", value=", ".join(m.get("tags", [])))
    ts = st.selectbox("Timestamp column", ts_options or [m.get("timestamp_column")],
                      index=ts_options.index(m["timestamp_column"]) if m.get("timestamp_column") in ts_options else 0)
    st.dataframe(pd.DataFrame([(env, p) for env, paths in list(m["environments"].items()) + [("actuals", m.get("actuals", []))]
                               for p in paths], columns=["environment", "file"]), hide_index=True, width="stretch")
    if st.button("Save", type="primary"):
        registry.update_model(m["id"], name=name, tags=[t.strip() for t in tags.split(",") if t.strip()], timestamp_column=ts)
        st.rerun()

with st.container(border=True):
    st.markdown("**Danger zone**")
    confirm = st.checkbox(f"I understand that deleting **{m['name']}** removes it from the registry (files stay on disk).")
    if st.button("Delete model", disabled=not confirm):
        registry.delete_model(m["id"])
        st.rerun()
