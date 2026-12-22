import math

import pandas as pd
import psycopg

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.db import get_connection
from app.model import get_artifact
from app.schemas import CarRequest, PredictionResponse

from pathlib import Path
from fastapi.responses import FileResponse

app = FastAPI(
    title="CarPrice API",
    description="Used car price prediction service",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.exception_handler(psycopg.Error)
async def database_error_handler(request, exc):
    return JSONResponse(
        status_code=503,
        content={"detail": "Database unavailable"},
    )


@app.get("/health")
def health():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")

    artifact = get_artifact()

    return {
        "status": "ok",
        "database": "connected",
        "model_loaded": True,
        "model_version": artifact["version"],
    }


@app.get("/catalog")
def catalog():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT
                    brand,
                    year,
                    fuel,
                    transmission
                FROM cars
                ORDER BY brand, year DESC, fuel, transmission
            """)

            combinations = cur.fetchall()

    return {
        "combinations": combinations
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(car: CarRequest):

    # Проверка комбинации характеристик

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT EXISTS (
                    SELECT 1
                    FROM cars
                    WHERE brand = %s
                      AND year = %s
                      AND fuel = %s
                      AND transmission = %s
                ) AS valid
            """, (
                car.brand,
                car.year,
                car.fuel,
                car.transmission,
            ))

            valid = cur.fetchone()["valid"]

    if not valid:
        raise HTTPException(
            status_code=422,
            detail="Car combination not found in database",
        )

    # Загрузка модели

    artifact = get_artifact()

    model_group = "A"
    model = artifact["models"][model_group]

    features = pd.DataFrame(
        [car.model_dump()],
        columns=artifact["features"],
    )

    price = float(model.predict(features)[0])

    if not math.isfinite(price):
        raise HTTPException(
            status_code=503,
            detail="Invalid model prediction",
        )

    return PredictionResponse(
        price=round(max(0.0, price), 2),
        model_group=model_group,
        model_version=artifact["version"],
    )