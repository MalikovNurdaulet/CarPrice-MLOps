import os
import subprocess
import sys
from pathlib import Path
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
MODEL_PATH = MODEL_DIR / "model.joblib"
def bootstrap():
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
        print("Production model already exists")
        return
    print("Production model not found. Training...")
    subprocess.run(
        [sys.executable, "training/train.py"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "training/save_model.py"],
        check=True,
    )
    if not MODEL_PATH.exists():
        raise RuntimeError("Production model not created")
    print("Initial model is ready")
if __name__ == "__main__":
    bootstrap()