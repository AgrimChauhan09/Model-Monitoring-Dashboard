import io
from datetime import datetime

import pandas as pd
import streamlit as st

from monitoring import loader, registry, theme
from monitoring import model_data as md
from monitoring import monitors

FILE_TYPES = [s.lstrip(".") for s in loader.SUPPORTED_SUFFIXES]


def last_7_days(data: md.ModelData) -> list[int]:
    """Daily prediction counts for the 7 days ending today (wall clock, as Arize does)."""
    today = pd.Timestamp.now().normalize()
    days = pd.date_range(today - pd.Timedelta(days=6), today, freq="D")
    ts = pd.concat([df[md.TS] for df in data.envs.values() if df is not None] or [pd.Series(dtype="datetime64[ns]")])
    counts = ts.dt.normalize().value_counts()
    return [int(counts.get(d, 0)) for d in days]


@st.dialog("New ML Model", width="large")
def new_model_dialog():
    st.caption("Upload JSONL / JSON / CSV exports. Predictions need a per-class score column "
               "(a list of {class_name, score}); actuals are joined on the shared ID column.")
    name = st.text_input("Model name", placeholder="e.g. demand-forecast-v2")
    prod = st.file_uploader("Production predictions", type=FILE_TYPES, accept_multiple_files=True)
    train = st.file_uploader("Training predictions (optional)", type=FILE_TYPES, accept_multiple_files=True)
    val = st.file_uploader("Validation predictions (optional)", type=FILE_TYPES, accept_multiple_files=True)
    acts = st.file_uploader("Actuals (optional)", type=FILE_TYPES, accept_multiple_files=True)
    rule = st.selectbox("Prediction label rule", ["argmax", "exceedance"],
                        format_func={"argmax": "Argmax (highest score)", "exceedance": "Exceedance: P(level ≥ k) ≥ 0.5"}.get)
    if not st.button("Create model", type="primary", disabled=not (name and prod)):
        return
    sample = loader.read_records(io.BytesIO(prod[0].getvalue()), prod[0].name)
    score_col = loader.find_score_column(sample)
    if score_col is None:
        st.error("The production file has no per-class score column, so it cannot be registered as a classification model.")
        return
    _, info = loader.flatten_scores(sample, score_col)
    schema = loader.infer_schema(sample, exclude=[score_col])
    ts = next((c for c in schema.datetime_columns if "time" in c.lower()), None) or next(iter(schema.datetime_columns), None)
    model_id = registry.slugify(name)
    files = {env: [registry.save_upload(model_id, env, f.name, f.getvalue()) for f in up]
             for env, up in (("production", prod), ("training", train), ("validation", val))}
    actuals = [registry.save_upload(model_id, "actuals", f.name, f.getvalue()) for f in acts]
    try:
        registry.register_model(name, "multi_class" if len(info.class_names) > 2 else "score_categorical",
                                files, actuals, ts, rule)
    except ValueError as e:
        st.error(str(e))
        return
    st.rerun()


@st.dialog("Import Status", width="large")
def import_status_dialog(models):
    rows = []
    for m in models:
        for env, paths in list(m["environments"].items()) + [("actuals", m.get("actuals", []))]:
            for p in paths:
                path = registry.resolve(p)
                status, n = "Missing", None
                if path.exists():
                    try:
                        n = len(loader.read_records(str(path)))
                        status = "Imported"
                    except Exception as e:  # surfaced to the user as an import failure
                        status = f"Failed: {e}"
                rows.append({"model": m["name"], "environment": env, "file": path.name, "rows": n, "status": status})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for m in models:
        for issue in md.load_model_data(m).issues:
            st.warning(f"{m['name']}: {issue}")


theme.breadcrumb([("ML Models", None)])
models = registry.list_models()
c1, _, c3, c4 = st.columns([3, 5, 1.2, 1.4])
query = c1.text_input("Search", placeholder="Search by name", label_visibility="collapsed", icon=":material/search:")
if c3.button("Import Status", width="stretch"):
    import_status_dialog(models)
if c4.button("New ML Model", icon=":material/add:", type="primary", width="stretch"):
    new_model_dialog()

rows = []
for i, m in enumerate(sorted(models, key=lambda m: m["name"].lower()), start=1):
    if query and query.lower() not in m["name"].lower():
        continue
    data = md.load_model_data(m)
    mon = monitors.evaluate(m)
    triggered = int((mon["status"] == "Triggered").sum()) if len(mon) else 0
    volume = last_7_days(data)
    created = datetime.fromisoformat(m["created_at"]).strftime("%m/%d/%Y, %I:%M %p")
    tags = ", ".join(m.get("tags", [])) or '<span class="az-muted">&#9906;</span>'
    rows.append(
        f'<tr><td class="az-muted">{i}</td>'
        f'<td><a href="model?id={theme.esc(m["id"])}" target="_self">{theme.esc(m["name"])}</a></td>'
        f'<td>{theme.esc(m["type"])}</td><td>{triggered}</td>'
        f'<td>{theme.sparkline(volume)} &nbsp;{sum(volume):,}</td><td>{tags}</td>'
        f'<td class="az-muted">{created}</td><td class="az-muted">···</td></tr>'
    )

header = "".join(f"<th>{h}</th>" for h in ["#", "Name", "Type", "Triggered Monitors", "Last 7 Days Volume", "Tags", "Created At", ""])
body = "".join(rows) or '<tr><td colspan="8" class="az-muted">No models match your search.</td></tr>'
st.markdown(f'<table class="az-table"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>', unsafe_allow_html=True)
st.caption("Last 7 Days Volume counts predictions whose timestamp falls in the 7 days ending today.")
