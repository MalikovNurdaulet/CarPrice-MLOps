import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
from scipy import stats

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
ALPHA = 0.05
POWER = 0.8
RUNS = 1000


def design_experiment(errors_a, errors_b, target_pct=5.0):
    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)
    if (len(a) != len(b) or len(a) < 4 or not np.isfinite(a).all()
            or not np.isfinite(b).all() or np.any(a < 0) or np.any(b < 0)):
        raise ValueError("Invalid paired historical errors")
    avg, std = float(a.mean()), float(a.std(ddof=1))
    if avg <= 0 or std <= 0:
        raise ValueError("Historical baseline MAE and SD must be above zero")

    rng = np.random.default_rng(42)
    n = len(a) // 2
    # Disjoint historical subsets; one proxy unit per observation.
    splits = np.stack([rng.permutation(len(a))[:2*n] for _ in range(RUNS)])
    left = a[splits[:, :n]]
    right = a[splits[:, n:]]
    p_aa = stats.ttest_ind(left, right, equal_var=False, axis=1).pvalue
    if not np.isfinite(p_aa).all():
        raise ValueError("A/A produced undefined statistics")
    false_count = int(np.sum(p_aa < ALPHA))
    low, high = map(int, stats.binom.ppf([0.025, 0.975], RUNS, ALPHA))
    factor = 2 * (stats.norm.ppf(1-ALPHA/2) + stats.norm.ppf(POWER))**2

    def required_n(pct):
        delta = avg * pct / 100
        return max(2, math.ceil(factor * std**2 / delta**2))

    power_rows = []
    for pct in sorted({1.0, 3.0, 5.0, float(target_pct)}):
        p = stats.ttest_ind(
            left, right * (1 - pct/100), equal_var=False, axis=1
        ).pvalue
        if not np.isfinite(p).all():
            raise ValueError("Power simulation produced undefined statistics")
        power_rows.append({
            "effect_pct": pct,
            "power": float(np.mean(p < ALPHA)),
            "required_per_group": required_n(pct),
        })

    # Paired bootstrap, only for OFFLINE accuracy on the same proxy units.
    difference = b - a
    boot = np.array([
        rng.choice(difference, size=len(difference), replace=True).mean()
        for _ in range(RUNS)
    ])
    ci = np.percentile(boot, [2.5, 97.5]).tolist()
    return {
        "historical_proxy_units": len(a),
        "simulated_per_group": n,
        "iterations": RUNS,
        "baseline_mae": avg,
        "baseline_sd": std,
        "aa_false_count": false_count,
        "aa_false_rate": false_count/RUNS,
        "aa_expected_count_interval": [low, high],
        "aa_pass": bool(low <= false_count <= high),
        "power_rows": power_rows,
        "target_effect_pct": float(target_pct),
        "required_per_group": required_n(target_pct),
        "mde_pct_at_simulated_n": float(100*math.sqrt(factor*std**2/n)/avg),
        "offline_mae_A": avg,
        "offline_mae_B": float(b.mean()),
        "offline_paired_delta": float(difference.mean()),
        "offline_paired_ci95": ci,
    }


def prepare():
    experiment_id = os.environ["AB_EXPERIMENT_ID"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", experiment_id):
        raise ValueError("Invalid AB_EXPERIMENT_ID")
    mode = os.getenv("AB_MODE", "aa").lower()
    if mode not in ("aa", "ab"):
        raise ValueError("AB_MODE must be aa or ab")
    days = int(os.getenv("AB_DURATION_DAYS", "14"))
    followup = int(os.getenv("AB_FEEDBACK_DAYS", "30"))
    target = float(os.getenv("AB_TARGET_EFFECT_PCT", "5"))
    if days < 7 or days % 7 or followup < 1 or not 0 < target < 100:
        raise ValueError("Duration must be whole weeks; invalid follow-up or effect")

    manifest_path = MODEL_DIR / f"experiment_{experiment_id}.json"
    snapshot_path = MODEL_DIR / f"experiment_{experiment_id}.joblib"
    if manifest_path.exists() or snapshot_path.exists():
        raise FileExistsError("Experiment ID already exists; choose a new ID")

    artifact = joblib.load(MODEL_DIR / "model.joblib")
    errors = artifact.get("holdout_errors")
    if not errors:
        raise ValueError("Retrain with updated train.py before preparing experiment")

    design = design_experiment(errors["A"], errors["B"], target)
    print(json.dumps(design, indent=2))
    if mode == "ab" and not design["aa_pass"]:
        raise ValueError("Historical A/A calibration outside expected interval; review criterion")

    started = datetime.now(timezone.utc)
    ended = started + timedelta(days=days)
    manifest = {
        "experiment_id": experiment_id,
        "mode": mode,
        "salt": experiment_id,
        "model_version": artifact["version"],
        "starts_at": started.isoformat(),
        "ends_at": ended.isoformat(),
        "analysis_at": (ended + timedelta(days=followup)).isoformat(),
        "followup_days": followup,
        "alpha": ALPHA,
        "target_power": POWER,
        "max_latency_ratio": 1.2,
        "max_error_delta_pp": 1.0,
        "design": design,
    }
    # Immutable pair for experiment; Airflow continues updating model.joblib.
    joblib.dump(artifact, snapshot_path)
    tmp_manifest = manifest_path.with_suffix(".tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2))
    tmp_manifest.replace(manifest_path)
    print("Experiment prepared:", manifest_path)
    print("Frozen model snapshot:", snapshot_path)


if __name__ == "__main__":
    prepare()
