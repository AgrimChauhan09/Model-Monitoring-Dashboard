# Model Monitor (Arize-style ML observability on Evidently)

A local ML observability app whose layout follows Arize AX: an ML Models list, a model page with
Performance / Drift / Embeddings / Monitor / Dashboard tabs, managed monitors, and global Monitors and
Dashboards pages. Drift, data quality and classification quality are computed with
[Evidently](https://github.com/evidentlyai/evidently) 0.7.x. Nothing is sent to any cloud service.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Deploy on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Click **Create app** and pick this repository, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python **3.12**.
4. Deploy. On Streamlit Cloud, models added through **New ML Model** are kept only until the app restarts.
   To keep a model permanently, commit its files and `data/models.json` to the repository.

## Pages

| Page | What it shows |
| --- | --- |
| Home | Model count, triggered monitors, prediction totals, recent models |
| ML Models | Searchable table: Name, Type, Triggered Monitors, Last 7 Days Volume (sparkline), Tags, Created At. **Import Status** lists every registered file and whether it loads. **New ML Model** uploads production, training and validation predictions plus actuals |
| Model › Performance | Toolbar: environment (Production / Training / Validation), version, time range, metric, granularity, **Filter by**, **Compare** (dataset B). "Primary Dataset" chart shows the metric over time on top of traffic. Sub-views: **Table** (timestamp, prediction ID, labels, scores, actuals, extra columns), **Embeddings Projector**, **Slices** (worst performing slices and a performance heat map per feature, with **View Feature Details**), **More Charts** (confusion matrix, class distributions, Evidently classification report) |
| Model › Drift | Baseline selector (training, a fixed production range, or a production slice comparison), drift metric (PSI, JS distance, KL divergence), prediction drift over time, prediction label distribution comparison, per-class score drift, and a feature drift table with distribution comparison and drift over time per feature. The full Evidently report can be shown or downloaded |
| Model › Monitor | Managed monitors (performance, drift and data quality toggles), custom monitors (**New Monitor**), and status for each monitor: Triggered, No Data or Healthy |
| Model › Dashboard | Volume by day, average score per class, label distribution, data quality checks, Evidently data summary |
| Monitors | Every monitor across models, filterable and exportable to CSV |
| Dashboards | One dashboard per model |
| Settings | Rename, tag, change the timestamp column, delete a model |

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Navigation (sidebar sections, hidden model page) |
| `views/` | One script per page |
| `monitoring/registry.py` | Model registry in `data/models.json`: environments, actuals, baseline, monitors |
| `monitoring/model_data.py` | Loading and joining, filters, time buckets, metrics, slices, baselines |
| `monitoring/monitors.py` | Managed and custom monitor evaluation |
| `monitoring/evidently_reports.py` | Evidently `DataDriftPreset`, `ValueDrift`, `DataSummaryPreset`, `ClassificationPreset` |
| `monitoring/loader.py` | File reading, schema inference, score flattening, ID diagnostics |
| `monitoring/quality.py` | Integrity checks |
| `monitoring/theme.py` | Dark theme CSS, tables, pills, heat strips, Plotly styling |
| `data/sc-pcs-test-zb/` | The provided prediction and actual exports |

## How values are computed

- **Prediction label.** The exports contain per-class scores but no label. The default rule is **argmax**,
  which matches the labels Arize shows for this model (`demand_level_1`). The model **Config** popover can
  switch to an exceedance rule: the highest level whose score is at least a threshold.
- **Actuals** are joined to every environment on the shared ID column (`prediction_id`).
- **Performance metrics** (accuracy, macro/micro/weighted precision, recall, F1) use matched rows only.
  AUC, calibration and log loss are not offered, because the scores do not sum to 1 and are not class
  probabilities.
- **Drift** uses Evidently with PSI by default (threshold 0.1, the Evidently default). Columns with one
  identical value in both windows count as no change. Identifier-like columns (every value unique) are not
  compared.
- **Monitors** are evaluated on the latest 7 days of available production data against the saved baseline.
- **Last 7 Days Volume** uses the wall clock, as Arize does, so old data shows 0.

## Limitations with the provided files

- **No performance metrics.** None of the 840 production predictions (2026-10-18/19, all scored at
  2026-10-17 09:42 UTC) matches an actual (2026-09-08 → 09-15), so accuracy and the other metrics show
  "No data". Uploading actuals for 2026-10-18/19 fills them in. Actual IDs carry the horizon suffix (`_1d`),
  so `_2d` predictions match only if the actuals file has `_2d` IDs too.
- **No training data.** The Training and Validation environments are empty. The default drift baseline
  compares `forecast_horizon` = 1 against `forecast_horizon` = 2 within the same batch:
  - `date`, `dow`, `woy` and `weekend_ind` drift by construction, because the two horizons forecast different
    days.
  - Score drift is close to 0.
- **Single timestamp.** All production predictions share one timestamp, so the over-time charts have a
  single bucket.
- **Labels with no score.** `demand_level_0` (68% of actuals) has no score, and argmax can never predict it.
  `actual_label` is capped at `demand_level_10`.
