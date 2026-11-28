"""Local model registry stored in data/models.json (models, environments, baselines, monitors)."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REGISTRY = DATA_DIR / "models.json"
SEED_REGISTRY = ROOT / "sample_data" / "models.json"
ENVIRONMENTS = ["production", "training"]


def _read() -> dict:
    """The registry; when it is missing or has no models (e.g. a new deploy) it starts from the bundled sample models."""
    data = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {"models": []}
    if not data.get("models") and SEED_REGISTRY.exists():
        data = json.loads(SEED_REGISTRY.read_text(encoding="utf-8"))
        _write(data)
    return data


def _write(data: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(data, indent=2), encoding="utf-8")


def list_models() -> list[dict]:
    return _read()["models"]


def get_model(model_id: str) -> dict | None:
    return next((m for m in list_models() if m["id"] == model_id), None)


def update_model(model_id: str, **changes) -> None:
    data = _read()
    for m in data["models"]:
        if m["id"] == model_id:
            m.update(changes)
    _write(data)


def delete_model(model_id: str) -> None:
    data = _read()
    data["models"] = [m for m in data["models"] if m["id"] != model_id]
    _write(data)


def resolve(path: str) -> Path:
    return ROOT / path


def file_signature(paths: list[str]) -> tuple:
    """Paths with modification times, used as a cache key so edits invalidate cached data."""
    return tuple((p, resolve(p).stat().st_mtime if resolve(p).exists() else None) for p in paths)


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower()


def save_upload(model_id: str, folder: str, name: str, data: bytes) -> str:
    target = DATA_DIR / model_id / folder / Path(name).name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target.relative_to(ROOT).as_posix()


def register_model(name: str, model_type: str, files: dict[str, list[str]], actuals: list[str],
                   timestamp_column: str | None, rule: str) -> dict:
    data = _read()
    model_id = slugify(name)
    if any(m["id"] == model_id for m in data["models"]):
        raise ValueError(f"A model with id '{model_id}' already exists.")
    model = {
        "id": model_id,
        "name": name,
        "type": model_type,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tags": [],
        "prediction_label_rule": rule,
        "exceedance_threshold": 0.5,
        "timestamp_column": timestamp_column,
        "environments": {env: files.get(env, []) for env in ENVIRONMENTS},
        "actuals": actuals,
        "baseline": ({"type": "model", "env": "training"} if files.get("training")
                     else {"type": "model", "env": "production", "weeks": 2, "delay_days": 3}),
        "managed_monitors": {"performance": True, "drift": True, "data_quality": True},
        "custom_monitors": [],
    }
    data["models"].append(model)
    _write(data)
    return model
