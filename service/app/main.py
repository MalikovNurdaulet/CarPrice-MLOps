import logging
import math
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from app.ab import (
    assign_group, get_ab_stats, get_visitor, log_prediction, log_failure,
    record_feedback, set_visitor_cookie,
)
from app.db import get_connection
from app.experiment import active_experiment, snapshot_path
from app.model import get_artifact
from app.schemas import CarRequest, FeedbackRequest, PredictionResponse

app = FastAPI(
    title="CarPrice API",
    description="Used car price prediction service",
    version="1.2.0",
)
STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/ab", include_in_schema=False)
def ab_report():
    return FileResponse(STATIC_DIR / "ab.html")


@app.exception_handler(psycopg.Error)
async def database_error_handler(request, exc):
    return JSONResponse(status_code=503, content={"detail": "Database unavailable"})


@app.get("/health")
def health():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
    manifest = active_experiment()
    artifact = get_artifact(snapshot_path(manifest) if manifest else None)
    return {
        "status": "ok",
        "database": "connected",
        "model_loaded": True,
        "model_version": artifact["version"],
        "experiment_id": manifest["experiment_id"] if manifest else "production",
        "experiment_mode": manifest["mode"] if manifest else "off",
    }


@app.get("/catalog")
def catalog():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT brand, year, fuel, transmission
                FROM cars
                ORDER BY brand, year DESC, fuel, transmission
            """)
            combinations = cur.fetchall()
    return {"combinations": combinations}


@app.post("/predict", response_model=PredictionResponse)
def predict(car: CarRequest, request: Request, response: Response):
    start = perf_counter()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT EXISTS (
                    SELECT 1 FROM cars
                    WHERE brand = %s AND year = %s
                    AND fuel = %s AND transmission = %s
                ) AS valid
            """, (car.brand, car.year, car.fuel, car.transmission))
            valid = cur.fetchone()["valid"]
    if not valid:
        raise HTTPException(status_code=422, detail="Car combination not found in database")

    visitor_id = get_visitor(request) or uuid4()
    manifest = active_experiment()
    group = assign_group(visitor_id, manifest["salt"]) if manifest else "A"
    served = group if manifest and manifest["mode"] == "ab" else "A"

    try:
        artifact = get_artifact(snapshot_path(manifest) if manifest else None)
        if manifest and artifact["version"] != manifest["model_version"]:
            raise RuntimeError("Frozen model version mismatch")
        features = pd.DataFrame([car.model_dump()], columns=artifact["features"])
        price = float(artifact["models"][served].predict(features)[0])
        if not math.isfinite(price):
            raise RuntimeError("Non-finite prediction")
        price = round(max(0.0, price), 2)
        latency = (perf_counter() - start) * 1000
        prediction_id = log_prediction(
            visitor_id, group, served, artifact["version"], car, price, manifest, latency,
        )
    except Exception:
        logger.exception("Prediction failed")
        try:
            log_failure(visitor_id, manifest, group, served, 503, (perf_counter() - start)*1000)
        except Exception:
            logger.exception("Experiment failure log unavailable")
        failure = JSONResponse(status_code=503, content={"detail": "Prediction unavailable"})
        set_visitor_cookie(failure, visitor_id)
        return failure

    set_visitor_cookie(response, visitor_id)
    return PredictionResponse(
        prediction_id=prediction_id,
        price=price,
        model_group=group,
        served_model=served,
        experiment_id=manifest["experiment_id"] if manifest else "production",
        model_version=artifact["version"],
    )


@app.post("/feedback")
def feedback(data: FeedbackRequest, request: Request):
    visitor_id = get_visitor(request)
    if visitor_id is None or not record_feedback(
        visitor_id, data.prediction_id, data.actual_price
    ):
        raise HTTPException(status_code=404, detail="Prediction not found")
    return {"status": "saved"}


@app.get("/ab/stats")
def ab_stats():
    return get_ab_stats()
