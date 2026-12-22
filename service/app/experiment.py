import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))


def utcnow():
    return datetime.now(timezone.utc)


def parse_time(value):
    return datetime.fromisoformat(value)


def load_manifest(experiment_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", experiment_id):
        raise HTTPException(status_code=503, detail="Invalid experiment ID")
    try:
        manifest = json.loads(
            (MODEL_DIR / f"experiment_{experiment_id}.json").read_text()
        )
        if manifest["experiment_id"] != experiment_id:
            raise ValueError("Experiment identity mismatch")
        return manifest
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=503, detail="Experiment not prepared") from exc


def configured_experiment():
    experiment_id = os.getenv("AB_EXPERIMENT_ID", "").strip()
    return load_manifest(experiment_id) if experiment_id else None


def active_experiment():
    manifest = configured_experiment()
    if manifest and (
        parse_time(manifest["starts_at"]) <= utcnow() < parse_time(manifest["ends_at"])
    ):
        return manifest
    return None


def snapshot_path(manifest):
    return MODEL_DIR / f"experiment_{manifest['experiment_id']}.joblib"
