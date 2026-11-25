"""Dataset-specific integrity checks that complement Evidently's generic data summary."""
from __future__ import annotations

import pandas as pd

from .loader import LEVEL_SUFFIX, ScoreInfo, score_structure


def _check(name: str, status: str, value, detail: str) -> dict:
    return {"check": name, "status": status, "value": str(value), "detail": detail}


def prediction_checks(df: pd.DataFrame, key: str, info: ScoreInfo) -> pd.DataFrame:
    structure = score_structure(df[info.score_columns].to_numpy())
    dup = int(df[key].duplicated().sum())
    missing = int(df.isna().sum().sum())
    rows = [
        _check("Duplicate IDs", "FAIL" if dup else "PASS", dup, f"Duplicated values in `{key}`."),
        _check("Missing values", "FAIL" if missing else "PASS", missing, "Null cells across all prediction columns."),
        _check(
            "Score class set consistent",
            "FAIL" if info.rows_with_class_mismatch else "PASS",
            info.rows_with_class_mismatch,
            f"Rows whose `{info.source_column}` list does not contain exactly {len(info.class_names)} classes.",
        ),
        _check(
            "Scores within [0, 1]",
            "FAIL" if structure["out_of_unit_range"] else "PASS",
            structure["out_of_unit_range"],
            f"Observed range {structure['min_score']:.4g} to {structure['max_score']:.4g}.",
        ),
        _check(
            "Scores sum to 1 per row",
            "INFO",
            f"{structure['share_rows_sum_to_one']:.1%}",
            f"Row sums range {structure['row_sum_min']:.3f} to {structure['row_sum_max']:.3f} "
            f"(median {structure['row_sum_median']:.3f}); scores are not a softmax over exclusive classes "
            "when this share is low.",
        ),
        _check(
            "Scores non-increasing across levels",
            "INFO",
            f"{structure['share_non_increasing']:.1%}",
            "A share of 100% is consistent with cumulative / exceedance scores, i.e. P(level >= k).",
        ),
    ]
    return pd.DataFrame(rows)


def actual_checks(df: pd.DataFrame, key: str, label_col: str | None, numeric_cols: list[str]) -> pd.DataFrame:
    dup = int(df[key].duplicated().sum())
    missing = int(df.isna().sum().sum())
    rows = [
        _check("Duplicate IDs", "FAIL" if dup else "PASS", dup, f"Duplicated values in `{key}`."),
        _check("Missing values", "FAIL" if missing else "PASS", missing, "Null cells across all actual columns."),
    ]
    if label_col is None:
        rows.append(_check("Label column", "FAIL", "-", "No column resembling the prediction class names was found."))
        return pd.DataFrame(rows)
    levels = df[label_col].astype(str).map(lambda v: int(m.group(2)) if (m := LEVEL_SUFFIX.match(v)) else None)
    for num in numeric_cols:
        if levels.isna().any():
            break
        mismatch = levels != df[num]
        capped = mismatch & (df[num] > levels) & (levels == levels.max())
        other = int((mismatch & ~capped).sum())
        rows.append(
            _check(
                f"`{label_col}` consistent with `{num}`",
                "FAIL" if other else "PASS",
                other,
                f"{int(mismatch.sum())} rows differ; {int(capped.sum())} of them have `{num}` above the top level "
                f"{int(levels.max())} and are labelled with the top level (label is capped).",
            )
        )
    return pd.DataFrame(rows)
