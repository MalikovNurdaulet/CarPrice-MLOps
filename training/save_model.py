import math
import os
from pathlib import Path

import joblib


MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))


def save_model():
    candidate_path = MODEL_DIR / "model_new.joblib"
    production_path = MODEL_DIR / "model.joblib"

    artifact = joblib.load(candidate_path)

    baseline = artifact["baseline_mae"]

    mae_a = artifact["metrics"]["A"]["mae"]
    mae_b = artifact["metrics"]["B"]["mae"]

    accepted = all(
        math.isfinite(mae) and mae < baseline
        for mae in [mae_a, mae_b]
    )

    if not accepted:
        print("Warning: models did not pass the quality gate")

        if not production_path.exists():
            raise RuntimeError("No production model available")

        return

    candidate_path.replace(production_path)

    print("Production models updated successfully")
    print(f"Random Forest MAE: {mae_a:.2f}")
    print(f"CatBoost MAE: {mae_b:.2f}")

if __name__ == "__main__":
    save_model()