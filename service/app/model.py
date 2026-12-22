import os
from pathlib import Path
from threading import Lock

import joblib
from fastapi import HTTPException


MODEL_PATH = (
    Path(os.getenv("MODEL_DIR", "/models"))
    / "model.joblib"
)

_artifact = None
_signature = None
_lock = Lock()


def get_artifact():
    global _artifact, _signature

    with _lock:
        try:
            with MODEL_PATH.open("rb") as file:
                stat = os.fstat(file.fileno())

                signature = (
                    stat.st_ino,
                    stat.st_mtime_ns,
                    stat.st_size,
                )

                if _artifact is None or signature != _signature:
                    _artifact = joblib.load(file)
                    _signature = signature

                    print(
                        f"Model loaded: {_artifact['version']}"
                    )

        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="Model unavailable",
            ) from exc

        return _artifact