import os
from pathlib import Path
from threading import Lock

import joblib
from fastapi import HTTPException

MODEL_PATH = Path(os.getenv("MODEL_DIR", "/models")) / "model.joblib"
_cache = {}
_lock = Lock()


def get_artifact(path=None):
    path = Path(path) if path is not None else MODEL_PATH
    with _lock:
        try:
            with path.open("rb") as file:
                stat = os.fstat(file.fileno())
                signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
                cached = _cache.get(path)
                if cached is None or cached[0] != signature:
                    artifact = joblib.load(file)
                    if not {"version", "models", "features"} <= artifact.keys():
                        raise ValueError("Invalid model bundle")
                    _cache[path] = (signature, artifact)
                    print(f"Model loaded: {artifact['version']}")
                return _cache[path][1]
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Model unavailable") from exc
