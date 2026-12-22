import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg

from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FEATURES = [
    "brand",
    "year",
    "km_driven",
    "fuel",
    "transmission",
]

CATEGORICAL = ["brand", "fuel", "transmission"]
TARGET = "price"

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))


def load_data():
    with psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "db"),
        port=5432,
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    brand,
                    year,
                    km_driven,
                    fuel,
                    transmission,
                    price
                FROM cars
                ORDER BY id
            """)

            columns = [col.name for col in cur.description]

            df = pd.DataFrame(
                cur.fetchall(),
                columns=columns,
            )

    df[TARGET] = df[TARGET].astype(float)

    return df


def evaluate(model, X_test, y_test):
    predictions = model.predict(X_test)

    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(
            mean_squared_error(y_test, predictions)
        )),
        "r2": float(r2_score(y_test, predictions)),
    }


def train():
    df = load_data()

    print(f"Rows from PostgreSQL: {len(df)}")

    df = df.drop_duplicates().reset_index(drop=True)

    print(f"Rows after deduplication: {len(df)}")

    X = df[FEATURES]
    y = df[TARGET]

    groups = pd.util.hash_pandas_object(X, index=False)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print(f"Train: {len(X_train)}")
    print(f"Test: {len(X_test)}")

    # Model A: Random Forest

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL,
            )
        ],
        remainder="passthrough",
    )

    model_a = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=2,
        )),
    ])

    model_a.fit(X_train, y_train)

    # Model B: CatBoost

    model_b = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="MAE",
        cat_features=CATEGORICAL,
        random_seed=42,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )

    model_b.fit(X_train, y_train)

    # Evaluation

    metrics_a = evaluate(model_a, X_test, y_test)
    metrics_b = evaluate(model_b, X_test, y_test)

    baseline_mae = float(mean_absolute_error(
        y_test,
        np.full(len(y_test), y_train.median()),
    ))

    print("\n=== MODEL A: RANDOM FOREST ===")
    print(metrics_a)

    print("\n=== MODEL B: CATBOOST ===")
    print(metrics_b)

    print(f"\nBaseline MAE: {baseline_mae:.2f}")

    # Save models

    artifact = {
        "version": datetime.now(timezone.utc).isoformat(),
        "features": FEATURES,
        "models": {
            "A": model_a,
            "B": model_b,
        },
        "metrics": {
            "A": metrics_a,
            "B": metrics_b,
        },
        "baseline_mae": baseline_mae,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    temporary_path = MODEL_DIR / "model_tmp.joblib"
    candidate_path = MODEL_DIR / "model_new.joblib"

    joblib.dump(artifact, temporary_path)
    temporary_path.replace(candidate_path)

    print(f"\nModels saved: {candidate_path}")


if __name__ == "__main__":
    train()