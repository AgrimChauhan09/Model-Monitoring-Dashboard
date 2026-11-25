"""Loading, schema inference, flattening and joining of prediction / actual records.

Nothing in here hardcodes the column names of a specific file: roles are inferred
from the stored values (types, uniqueness, nested score lists) so the same code
works for other exports with the same general shape.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATE_PREFIX = re.compile(r"^(\d{4}-\d{2}-\d{2})")
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?.*)?$")
LEVEL_SUFFIX = re.compile(r"^(.*?)(\d+)$")
SUPPORTED_SUFFIXES = (".jsonl", ".ndjson", ".json", ".csv")


# --------------------------------------------------------------------------- reading
def read_records(source, name: str | None = None) -> pd.DataFrame:
    """Read a JSONL / JSON / CSV path or uploaded buffer, keeping stored types as-is."""
    name = name or str(source)
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(source, dtype=str, keep_default_na=False, na_values=[""])
        return _decode_json_strings(df)
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(source, lines=True, dtype=False, convert_dates=False)
    if suffix == ".json":
        try:
            return pd.read_json(source, lines=True, dtype=False, convert_dates=False)
        except ValueError:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_json(source, dtype=False, convert_dates=False)
    raise ValueError(f"Unsupported file type '{suffix}'. Use one of {SUPPORTED_SUFFIXES}.")


def _decode_json_strings(df: pd.DataFrame) -> pd.DataFrame:
    """CSV exports store nested score lists as JSON strings; decode them back."""
    for col in df.columns:
        s = df[col].dropna()
        if len(s) and s.astype(str).str.startswith("[{").all():
            df[col] = df[col].map(lambda v: json.loads(v) if isinstance(v, str) else v)
    return df


def discover_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)


# --------------------------------------------------------------------------- profiling
def _value_type(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "null"
    if isinstance(v, list):
        return "list[dict]" if v and all(isinstance(e, dict) for e in v) else "list"
    return type(v).__name__


def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        types = sorted({_value_type(v) for v in s.head(500)} - {"null"})
        hashable = s.map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
        uniques = hashable.dropna().unique()
        rows.append(
            {
                "column": col,
                "stored_type": ", ".join(types) or "null",
                "non_null": int(s.notna().sum()),
                "missing": int(s.isna().sum()),
                "unique": int(len(uniques)),
                "sample_values": ", ".join(str(u)[:40] for u in uniques[:4]),
            }
        )
    return pd.DataFrame(rows)


def find_score_column(df: pd.DataFrame) -> str | None:
    """Return the column holding per-class scores as a list of {class, score} dicts."""
    for col in df.columns:
        s = df[col].dropna()
        if len(s) and s.map(lambda v: isinstance(v, list) and len(v) > 0 and all(isinstance(e, dict) for e in v)).all():
            return col
    return None


def _score_keys(sample: dict) -> tuple[str, str]:
    class_key = next((k for k, v in sample.items() if isinstance(v, str)), None)
    score_key = next((k for k, v in sample.items() if isinstance(v, (int, float)) and not isinstance(v, bool)), None)
    if class_key is None or score_key is None:
        raise ValueError(f"Could not identify class/score keys in score entry {sample}")
    return class_key, score_key


def _level_sort_key(name: str):
    m = LEVEL_SUFFIX.match(name)
    return (0, m.group(1), int(m.group(2))) if m else (1, name, 0)


@dataclass
class ScoreInfo:
    source_column: str
    class_key: str
    score_key: str
    class_names: list[str]
    score_columns: list[str]
    rows_with_class_mismatch: int


def flatten_scores(df: pd.DataFrame, col: str) -> tuple[pd.DataFrame, ScoreInfo]:
    first = df[col].dropna().iloc[0][0]
    class_key, score_key = _score_keys(first)
    records = df[col].map(lambda lst: {e[class_key]: e[score_key] for e in lst} if isinstance(lst, list) else {})
    wide = pd.DataFrame(records.tolist(), index=df.index)
    class_names = sorted(wide.columns, key=_level_sort_key)
    expected = set(class_names)
    mismatch = int(records.map(lambda r: set(r) != expected).sum())
    score_cols = [f"score_{c}" for c in class_names]
    wide = wide[class_names].astype(float)
    wide.columns = score_cols
    out = pd.concat([df.drop(columns=[col]), wide], axis=1)
    return out, ScoreInfo(col, class_key, score_key, class_names, score_cols, mismatch)


# --------------------------------------------------------------------------- roles
@dataclass
class Schema:
    id_columns: list[str] = field(default_factory=list)
    datetime_columns: list[str] = field(default_factory=list)
    numerical: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    constant: list[str] = field(default_factory=list)

    @property
    def features(self) -> list[str]:
        return self.numerical + self.categorical


def _is_datetime_like(s: pd.Series) -> bool:
    s = s.dropna()
    return len(s) > 0 and s.map(lambda v: isinstance(v, str) and bool(ISO_DATE.match(v))).all()


def infer_schema(df: pd.DataFrame, exclude: list[str] | None = None) -> Schema:
    exclude = set(exclude or [])
    schema = Schema()
    n = len(df)
    for col in df.columns:
        if col in exclude:
            continue
        s = df[col]
        if s.map(lambda v: isinstance(v, (list, dict))).any():
            continue
        nunique = s.nunique(dropna=True)
        is_id_name = col.lower() == "id" or col.lower().endswith("_id")
        if is_id_name or (s.dtype == object and nunique == n and n > 50):
            schema.id_columns.append(col)
            continue
        if _is_datetime_like(s):
            schema.datetime_columns.append(col)
            continue
        if nunique <= 1:
            schema.constant.append(col)
            continue
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            schema.numerical.append(col)
        else:
            schema.categorical.append(col)
    return schema


def find_join_keys(pred: pd.DataFrame, act: pd.DataFrame) -> list[str]:
    """Columns present in both files, ranked: unique-in-both id-like columns first."""
    common = [c for c in pred.columns if c in act.columns]

    def rank(c):
        unique_both = pred[c].is_unique and act[c].is_unique
        return (not unique_both, not c.lower().endswith("id"), c)

    return sorted(common, key=rank)


def find_actual_columns(act: pd.DataFrame, key: str, class_names: list[str]) -> dict:
    """Identify the label column (values look like prediction classes) and numeric value columns."""
    label_col, best_overlap = None, 0.0
    numeric_cols = []
    class_prefixes = {LEVEL_SUFFIX.match(c).group(1) for c in class_names if LEVEL_SUFFIX.match(c)}
    for col in act.columns:
        if col == key:
            continue
        s = act[col].dropna()
        if pd.api.types.is_numeric_dtype(s):
            numeric_cols.append(col)
            continue
        vals = s.astype(str)
        overlap = vals.isin(class_names).mean()
        if class_prefixes:
            overlap = max(overlap, vals.map(lambda v: any(v.startswith(p) for p in class_prefixes)).mean())
        if overlap > best_overlap:
            label_col, best_overlap = col, overlap
    return {"label": label_col, "label_match_share": best_overlap, "numeric": numeric_cols}


# --------------------------------------------------------------------------- predictions
def score_structure(scores: np.ndarray) -> dict:
    """Describe how per-class scores behave, so the decision rule is chosen from evidence."""
    row_sums = scores.sum(axis=1)
    non_increasing = (np.diff(scores, axis=1) <= 1e-9).all(axis=1) if scores.shape[1] > 1 else np.ones(len(scores), bool)
    return {
        "n_rows": int(len(scores)),
        "min_score": float(scores.min()),
        "max_score": float(scores.max()),
        "out_of_unit_range": int(((scores < 0) | (scores > 1)).sum()),
        "row_sum_min": float(row_sums.min()),
        "row_sum_median": float(np.median(row_sums)),
        "row_sum_max": float(row_sums.max()),
        "share_rows_sum_to_one": float(np.isclose(row_sums, 1.0, atol=1e-3).mean()),
        "share_rows_sum_gt_one": float((row_sums > 1 + 1e-3).mean()),
        "share_non_increasing": float(non_increasing.mean()),
    }


def level_parts(class_names: list[str]) -> tuple[str, list[int]] | None:
    matches = [LEVEL_SUFFIX.match(c) for c in class_names]
    if not all(matches) or len({m.group(1) for m in matches}) != 1:
        return None
    return matches[0].group(1), [int(m.group(2)) for m in matches]


def derive_predictions(df: pd.DataFrame, info: ScoreInfo, mode: str, threshold: float) -> pd.DataFrame:
    """Add `predicted_label` (+ `predicted_level`, `expected_level_truncated` where defined).

    mode="exceedance": score of class k is read as P(level >= k); prediction is the highest
                       level whose score >= threshold, or level 0 if none reaches it.
    mode="argmax":     scores are read as mutually exclusive class scores.
    """
    out = df.copy()
    scores = out[info.score_columns].to_numpy()
    parts = level_parts(info.class_names)
    if mode == "exceedance":
        if parts is None:
            raise ValueError("Exceedance interpretation needs class names ending in an integer level.")
        prefix, levels = parts
        levels_arr = np.array(levels)
        reached = scores >= threshold
        pred_level = np.where(reached.any(axis=1), np.where(reached, levels_arr, -1).max(axis=1), 0)
        out["predicted_level"] = pred_level
        out["predicted_label"] = [f"{prefix}{lvl}" for lvl in pred_level]
        out["expected_level_truncated"] = scores.sum(axis=1)
    else:
        idx = scores.argmax(axis=1)
        out["predicted_label"] = np.array(info.class_names)[idx]
        if parts is not None:
            out["predicted_level"] = np.array(parts[1])[idx]
    return out


# --------------------------------------------------------------------------- joining
def parse_id_date(ids: pd.Series) -> pd.Series:
    return pd.to_datetime(ids.astype(str).str.extract(DATE_PREFIX)[0], errors="coerce")


def join_records(pred: pd.DataFrame, act: pd.DataFrame, key: str) -> pd.DataFrame:
    return pred.merge(act, on=key, how="inner", suffixes=("", "_actual"))


def join_diagnostics(pred: pd.DataFrame, act: pd.DataFrame, key: str, pred_date_col: str | None) -> dict:
    pk, ak = pred[key].astype(str), act[key].astype(str)
    matched = int(pk.isin(set(ak)).sum())
    diag = {
        "key": key,
        "n_predictions": int(len(pred)),
        "n_actuals": int(len(act)),
        "duplicate_prediction_keys": int(pk.duplicated().sum()),
        "duplicate_actual_keys": int(ak.duplicated().sum()),
        "matched": matched,
        "prediction_match_rate": matched / len(pred) if len(pred) else 0.0,
        "actual_match_rate": int(ak.isin(set(pk)).sum()) / len(act) if len(act) else 0.0,
    }
    pred_dates = pd.to_datetime(pred[pred_date_col], errors="coerce") if pred_date_col else parse_id_date(pk)
    act_dates = parse_id_date(ak)
    diag["prediction_dates"] = pred_dates.dropna().dt.date.value_counts().sort_index()
    diag["actual_dates"] = act_dates.dropna().dt.date.value_counts().sort_index()
    diag["actual_date_source"] = "parsed from ID prefix" if act_dates.notna().any() else None
    diag["date_overlap"] = sorted(set(diag["prediction_dates"].index) & set(diag["actual_dates"].index))
    if pk.str.match(DATE_PREFIX).all() and ak.str.match(DATE_PREFIX).all():
        strip = lambda s: s.str.replace(DATE_PREFIX, "", regex=True)
        p_rest, a_rest = set(strip(pk)), set(strip(ak))
        diag["undated_key_overlap_pred"] = len(p_rest & a_rest) / len(p_rest) if p_rest else 0.0
        diag["undated_key_overlap_actual"] = len(p_rest & a_rest) / len(a_rest) if a_rest else 0.0
    return diag
