# ML Monitoring Dashboard (Evidently + Streamlit)

A local, Arize-style monitoring dashboard for the demand-level forecasting model exports in this folder.
It covers performance, data drift, prediction drift, data quality, monitors and alerts. All monitoring
calculations use [Evidently](https://github.com/evidentlyai/evidently) 0.7.x (`Report`, `Dataset`,
`DataDefinition`, presets). No cloud services are used.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Deploy on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Click **Create app** and pick this repository, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python **3.12**.
4. Deploy. Dependencies are installed from `requirements.txt`, and the theme comes from `.streamlit/config.toml`.

The app finds `.jsonl`, `.json` and `.csv` files next to `app.py`. It preselects files whose names contain
`pred` and `actual`. Any file can be replaced from the sidebar by uploading another one.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit dashboard (sidebar configuration, KPI cards, tabs) |
| `monitoring/loader.py` | Reading, column profiling, role inference, score flattening, joining, join diagnostics |
| `monitoring/evidently_reports.py` | Evidently drift, data summary and classification reports, plus result parsing |
| `monitoring/quality.py` | Integrity checks specific to these exports (score range and structure, label consistency) |
| `monitoring/alerts.py` | Rule-based monitors that produce `CRITICAL` / `WARNING` / `INFO` / `OK` alerts |
| `monitoring/ui.py` | CSS, KPI cards, alert cards, embedding of Evidently HTML reports |
| `.streamlit/config.toml` | Theme |

## What the data contains

Both files are **JSON Lines**, not CSV.

**`arize_predictions (1).jsonl`**: 840 rows, 21 columns, no missing values.

- `prediction_id` (unique, e.g. `2026-10-18_220_A_MSP_0_1d`) and `event_id` (the same ID without the horizon suffix).
- Segment and calendar fields, all stored as strings: `fleet` (8), `seat` (2), `base` (8), `hour_bin` (6),
  `timezone` (4), `dow`, `woy`, `weekend_ind`. Constant fields: `month`, `quarter`, `year`, `holiday_ind`,
  `within_*_holiday_ind`.
- `date` (2026-10-18 and 2026-10-19), `forecast_horizon` (1 or 2), and `prediction_timestamp`, which is a
  single value, `2026-10-17T09:42:38Z`.
- `prediction_score`: a list of `{class_name, score}` for `demand_level_1` … `demand_level_10`.
- `forecast_horizon` 1 corresponds to 2026-10-18 and horizon 2 to 2026-10-19 (420 rows each). The same 420
  segments appear in both.

**`arize_actuals_2026-09-08_2026-09-15.jsonl`**: 3,360 rows, 3 columns, no missing values.

- `prediction_id` (unique, same format, horizon `1d` only), covering 2026-09-08 → 2026-09-15 (420 per day).
- `actual_label` (`demand_level_0` … `demand_level_10`) and `actual_count` (0–15).

## How it works

1. **Schema inference.** Column roles (identifier, date/time, numerical, categorical, constant) are inferred
   from stored values, not hardcoded. The nested score list is found by its structure and flattened into
   `score_<class>` columns. The Schema tab shows every column profile and the inferred roles.
2. **Join.** The join key is picked from columns shared by both files, preferring ones unique in both. Here
   that is `prediction_id`, and it can be changed in the sidebar. The app joins with an inner join and reports
   match rates, duplicate keys and date coverage.
3. **Predicted label.** The file has scores only, with no predicted label. The scores are non-increasing across
   levels in 100% of rows, and the row sums range from 0.003 to 6.99 instead of equalling 1. That fits
   cumulative scores, P(level ≥ k), rather than exclusive class probabilities. The default rule
   (**Exceedance**) predicts the highest level whose score is at least a threshold (default 0.5, the median),
   or level 0 if no score reaches it. An **Argmax** rule is also available. Under these scores, argmax always
   returns `demand_level_1` and can never predict `demand_level_0`. The dashboard states this as an
   interpretation.
4. **Performance.** Evidently's `ClassificationPreset` runs on the matched rows (labels only). It gives
   accuracy, macro precision, recall and F1, and per-label metrics. A scikit-learn confusion matrix
   accompanies them.
5. **Drift.** Evidently's `DataDriftPreset` runs per column, with a configurable stat test and drift share.
   Drift flags come from Evidently's own pass/fail tests.
   - *Feature drift* covers the model input columns.
   - *Prediction drift* covers the raw per-class scores, the derived predicted label, and the score sum
     (expected level, truncated at 10).
   - The reference is either a slice of the predictions file (default: `forecast_horizon` 1 vs 2) or an
     uploaded reference predictions file. **Actuals are never used as a drift reference.** Columns whose
     reference and current values do not overlap are marked "by construction" and raise `INFO`, not
     `WARNING`.
6. **Data quality.** Evidently's `DataSummaryPreset` runs on each file without a reference. It is supplemented
   by integrity checks: duplicate IDs, missing values, a consistent class set, scores within [0, 1], score
   structure, and consistency between the label and the count.
7. **Alerts.** Rules cover the actuals match rate, accuracy and macro F1 thresholds (set in the sidebar),
   failed drift tests, dataset-level drift, and failed integrity checks. Alerts can be exported as CSV or JSON.

Each Evidently report can be shown inline (toggle) or downloaded as HTML.

## Limitations with the provided files

- **Performance metrics cannot be computed.** None of the 840 prediction IDs appears in the actuals.
  Predictions target 2026-10-18/19, while the actuals cover 2026-09-08 → 09-15. Segments match (fleet, seat,
  base and hour bin) but dates do not, so the dashboard shows the gap and lists what data is needed. It does
  not estimate the metrics. Load actuals for 2026-10-18/19 to fill the Performance tab.
- **No training or reference dataset.** All predictions come from one scoring batch, so drift over time
  cannot be observed. The default horizon-1 vs horizon-2 comparison only shows how the two slices of one
  batch differ:
  - `dow`, `woy` and `weekend_ind` differ by construction, because the two horizons forecast different days.
  - The per-class scores for the two horizons are nearly identical (mean absolute difference about 0.0006),
    so no prediction drift is detected.
- **Labels with no score.** `demand_level_0`, the most common actual label (68%), has no score in the
  predictions. It can only be predicted through the exceedance rule.
- **Capped labels.** `actual_label` is capped at `demand_level_10`. Eight rows have `actual_count` from 11 to
  15 but are labelled `demand_level_10`.
