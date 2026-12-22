from datetime import datetime, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator

PYTHON = "/opt/ml/venv/bin/python"
TRAINING = "/opt/ml/training"

with DAG(
    dag_id="train_model",
    description="Train Random Forest and CatBoost models",
    start_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1},
    tags=["mlops", "carprice"],
) as dag:

    check = BashOperator(
        task_id="check_data",
        bash_command=f"{PYTHON} {TRAINING}/check_data.py",
    )

    train = BashOperator(
        task_id="train_model",
        bash_command=f"{PYTHON} {TRAINING}/train.py",
    )

    save = BashOperator(
        task_id="save_model",
        bash_command=f"{PYTHON} {TRAINING}/save_model.py",
    )

    check >> train >> save