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

### Deploy on Render

The app is still Streamlit. Render runs it as a web service. `render.yaml` is in the repo.

1. In the [Render dashboard](https://dashboard.render.com), create a **Blueprint** from this repository (or a **Web Service** with the same settings).
2. Use Python **3.12**. Build command: `pip install -r requirements.txt`.
3. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false`
4. Deploy. Models added through **New ML Model** live on the instance disk and are lost when the service restarts or redeploys.
   To keep a model permanently, commit its files and `data/models.json` to the repository.

## Pages

| Page | What it shows |
| --- | --- |
| Home | Model count, triggered monitors, prediction totals, recent models |
| ML Models | Searchable table: Name, Type, Triggered Monitors, Last 7 Days Volume (sparkline), Tags, Created At. **Import Status** lists every registered file and whether it loads. **New ML Model** uploads production and training predictions plus actuals |
| Model › Performance | Toolbar: environment (Production / Training), version, time range, metric, granularity, **Filter by**, **Compare** (dataset B). "Primary Dataset" chart shows the metric over time on top of traffic. Sub-views: **Table** (timestamp, prediction ID, labels, scores, actuals, extra columns), **Embeddings Projector**, **Slices** (worst performing slices and a performance heat map per feature, with **View Feature Details**), **More Charts** (confusion matrix, class distributions, Evidently classification report) |
| Model › Drift | Toolbar: **Drift of** (Production / Training), version, time range, **Compared To** (Model Baseline or Custom Baseline), the gear icon to edit the Model Baseline, drift metric (PSI, JS distance, KL divergence), drift threshold and **Filter by**. **Prediction Drift Over Time**: traffic bars, drift line, threshold line, optional performance metric, and an orange evaluation window (24 hours, 72 hours or 7 days) that moves when you click a bar or point. **Distribution Comparison** of current and baseline predictions for that window. **Drift Breakdown** lists only the features whose drift is at or above the threshold, with a distribution comparison and drift over time for the selected feature. The full Evidently report can be shown or downloaded |
| Model › Monitor | Counts by status, the **Custom Drift Monitors** table, managed monitor toggles (performance, drift, data quality) and every monitor's status: Triggered, No Data, Healthy or Muted. **New Drift Monitor** opens the monitor page: an alert history chart and distribution comparison on the left, and on the right the **Custom Drift Monitor Details** form (1 Define the Metric, 2 Define the Data, 3 Define the Alerting with a Single or Range manual threshold, 4 Define the Notification) with an **Audit Log**, mute and delete |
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
| `sample_data/` | The bundled prediction and actual JSONL files and their model entry. When `data/models.json` does not exist (a fresh clone or deploy), the app registers this model automatically |
| `data/` | Registry and uploaded files; git-ignored |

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
- **Baselines.** The **Model Baseline** is saved on the model: either the whole Training environment or
  N weeks of production data delayed by M days (default 2 weeks, 3 days). That production window ends
  `delay` days before the current range starts, so the baseline and the current window do not overlap.
  The anchor is the selected range (or the latest production timestamp when no range is selected), not today,
  because the exports are historical.
  A **Custom Baseline** is a fixed date range of Production or Training.
- **Drift over time.** Each point is the Evidently drift of the evaluation window ending at that bucket,
  compared with the baseline.
- **Monitors.** Managed monitors use the latest 7 days of production data against the Model Baseline. A
  custom drift monitor uses its own window (last N hours, days or weeks, optionally delayed) and baseline.
  Its alert history is one evaluation per day over the last 30 days of data. Notifications (Slack,
  PagerDuty, OpsGenie, webhook) are not connected; status is shown in the app only.
- **Last 7 Days Volume** uses the wall clock, as Arize does, so old data shows 0.

## Limitations with the provided files

- **Prediction labels.** Argmax gives `demand_level_1` for every prediction, so the prediction drift is 0
  and accuracy is about 0.19 (the same Micro Recall Arize shows).
- **No training data.** The Training environment is empty, so the Model Baseline uses production data.
- **Calendar features drift by construction.** `date`, `month`, `woy`, `quarter` and the holiday flags
  change as time moves on, so they show high drift against any earlier baseline.
- **Labels with no score.** `demand_level_0` (68% of actuals) has no score, and argmax can never predict it.
  `actual_label` is capped at `demand_level_10`.
