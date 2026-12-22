import hashlib
import math
import os
from statistics import mean
from uuid import UUID, uuid4
from datetime import timedelta

import numpy as np
from fastapi import HTTPException, Request, Response
from scipy.stats import binomtest, ttest_ind

from app.db import get_connection
from app.experiment import configured_experiment, load_manifest, parse_time, utcnow

COOKIE_NAME = "carprice_visitor"


def get_visitor(request: Request) -> UUID | None:
    try:
        return UUID(request.cookies.get(COOKIE_NAME, ""))
    except (ValueError, TypeError):
        return None


def set_visitor_cookie(response: Response, visitor_id: UUID):
    response.set_cookie(
        key=COOKIE_NAME, value=str(visitor_id),
        max_age=180 * 24 * 60 * 60, httponly=True,
        secure=os.getenv("AB_COOKIE_SECURE", "false").lower() == "true",
        samesite="lax",
    )


def assign_group(visitor_id, salt) -> str:
    digest = hashlib.sha256(f"{salt}:{visitor_id}".encode()).hexdigest()
    return "A" if int(digest, 16) % 2 == 0 else "B"


def insert_request(cur, request_id, visitor_id, manifest, group, served, status, latency):
    cur.execute("""
        INSERT INTO experiment_requests (
            request_id, experiment_id, visitor_id, model_group, served_model,
            model_version, status_code, latency_ms
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        request_id, manifest["experiment_id"], visitor_id, group, served,
        manifest["model_version"], status, latency,
    ))


def log_prediction(visitor_id, group, served, version, car, price, manifest, latency):
    prediction_id = uuid4()
    experiment_id = manifest["experiment_id"] if manifest else "production"
    mode = manifest["mode"] if manifest else "off"
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO prediction_logs (
                    prediction_id, visitor_id, model_group, model_version,
                    brand, year, km_driven, fuel, transmission, predicted_price,
                    experiment_id, experiment_mode, served_model
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                prediction_id, visitor_id, group, version,
                car.brand, car.year, car.km_driven, car.fuel,
                car.transmission, price, experiment_id, mode, served,
            ))
            if manifest:
                insert_request(cur, prediction_id, visitor_id, manifest, group, served, 200, latency)
    return prediction_id


def log_failure(visitor_id, manifest, group, served, status, latency):
    if manifest:
        with get_connection() as conn:
            with conn.cursor() as cur:
                insert_request(cur, uuid4(), visitor_id, manifest, group, served, status, latency)


def record_feedback(visitor_id, prediction_id, actual_price):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT experiment_id, experiment_mode, created_at
                FROM prediction_logs
                WHERE prediction_id = %s AND visitor_id = %s
                FOR UPDATE
            """, (prediction_id, visitor_id))
            row = cur.fetchone()
            if row is None:
                return False
            if row["experiment_mode"] in ("aa", "ab"):
                manifest = load_manifest(row["experiment_id"])
                deadline = min(
                    row["created_at"] + timedelta(days=manifest["followup_days"]),
                    parse_time(manifest["analysis_at"]),
                )
                if utcnow() >= deadline:
                    raise HTTPException(status_code=409, detail="Feedback window closed")
            cur.execute("""
                UPDATE prediction_logs
                SET actual_price = %s, feedback_at = now()
                WHERE prediction_id = %s AND visitor_id = %s
            """, (actual_price, prediction_id, visitor_id))
            return True


def bootstrap_ci(a, b, runs=1000):
    rng = np.random.default_rng(42)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diffs = np.array([
        rng.choice(b, size=len(b), replace=True).mean()
        - rng.choice(a, size=len(a), replace=True).mean()
        for _ in range(runs)
    ])
    return np.percentile(diffs, [2.5, 97.5]).tolist()


def get_ab_stats():
    manifest = configured_experiment()
    if not manifest:
        return {"experiment": None, "state": "off"}

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT model_group,
                    COUNT(DISTINCT visitor_id) AS users,
                    COUNT(*) AS requests,
                    COUNT(*) FILTER (WHERE status_code >= 500) AS errors,
                    percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95
                FROM experiment_requests
                WHERE experiment_id = %s
                GROUP BY model_group
            """, (manifest["experiment_id"],))
            traffic = {row["model_group"]: row for row in cur.fetchall()}
            cur.execute("""
                SELECT model_group, visitor_id,
                    COUNT(*) AS predictions,
                    COUNT(actual_price) AS feedback,
                    AVG(ABS(predicted_price - actual_price)) AS visitor_mae
                FROM prediction_logs
                WHERE experiment_id = %s
                GROUP BY model_group, visitor_id
            """, (manifest["experiment_id"],))
            rows = cur.fetchall()

    now = utcnow()
    analysis_ready = now >= parse_time(manifest["analysis_at"])
    state = (
        "running" if now < parse_time(manifest["ends_at"])
        else "followup" if not analysis_ready
        else "finished"
    )
    groups, errors = {}, {}
    for group in ("A", "B"):
        group_rows = [row for row in rows if row["model_group"] == group]
        t = traffic.get(group, {})
        users = t.get("users", 0)
        requests = t.get("requests", 0)
        failures = t.get("errors", 0)
        e = [float(row["visitor_mae"]) for row in group_rows if row["visitor_mae"] is not None]
        errors[group] = e
        groups[group] = {
            "users": users,
            "requests": requests,
            "predictions": sum(row["predictions"] for row in group_rows),
            "feedback": sum(row["feedback"] for row in group_rows),
            "users_with_feedback": len(e),
            "feedback_rate_pct": round(100*len(e)/users, 2) if users else None,
            "error_rate_pct": round(100*failures/requests, 2) if requests else None,
            "p95_latency_ms": round(float(t["p95"]), 2) if t.get("p95") is not None else None,
            "mae": round(mean(e), 2) if analysis_ready and e else None,
        }

    total = groups["A"]["users"] + groups["B"]["users"]
    balance_p = float(binomtest(groups["A"]["users"], total, 0.5).pvalue) if total else None
    required = manifest["design"]["required_per_group"]
    result = {
        "experiment": manifest,
        "state": state,
        "groups": groups,
        "balance_p_value": balance_p,
        "required_per_group": required,
        "p_value": None,
        "delta": None,
        "ci95": None,
        "decision": "waiting_for_fixed_analysis_date",
        "guardrails_pass": None,
    }

    # During collection show only operational metrics, not significance.
    if not analysis_ready:
        return result
    if manifest["mode"] == "aa":
        result["decision"] = "technical_aa_only"
        return result
    a, b = errors["A"], errors["B"]
    if min(len(a), len(b)) < required:
        result["decision"] = "insufficient_feedback"
        return result

    ma, mb = mean(a), mean(b)
    delta = mb - ma
    result["delta"] = round(delta, 2)
    result["ci95"] = bootstrap_ci(a, b)
    # Welch test at fixed final analysis time, user-level mean absolute errors.
    p = float(ttest_ind(a, b, equal_var=False).pvalue)
    if math.isfinite(p):
        result["p_value"] = p
    ga, gb = groups["A"], groups["B"]
    guards = (
        ga["p95_latency_ms"] is not None and gb["p95_latency_ms"] is not None
        and ga["error_rate_pct"] is not None and gb["error_rate_pct"] is not None
        and gb["p95_latency_ms"] <= ga["p95_latency_ms"] * manifest["max_latency_ratio"]
        and gb["error_rate_pct"] <= ga["error_rate_pct"] + manifest["max_error_delta_pp"]
    )
    result["guardrails_pass"] = bool(guards)
    meaningful = (
        ma > 0 and -delta / ma * 100 >= manifest["design"]["target_effect_pct"]
    )
    if (result["p_value"] is not None and p <= manifest["alpha"]
            and result["ci95"][1] < 0 and meaningful and guards):
        result["decision"] = "B_supported_review_feedback_bias"
    else:
        result["decision"] = "no_promotion_on_available_evidence"
    return result
