ALTER TABLE prediction_logs
    ADD COLUMN IF NOT EXISTS experiment_id TEXT NOT NULL DEFAULT 'legacy_unsalted',
    ADD COLUMN IF NOT EXISTS experiment_mode TEXT NOT NULL DEFAULT 'legacy',
    ADD COLUMN IF NOT EXISTS served_model CHAR(1);

CREATE INDEX IF NOT EXISTS ix_predictions_experiment
    ON prediction_logs (experiment_id, model_group, visitor_id);

CREATE TABLE IF NOT EXISTS experiment_requests (
    request_id UUID PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    visitor_id UUID NOT NULL,
    model_group CHAR(1) NOT NULL CHECK (model_group IN ('A', 'B')),
    served_model CHAR(1) NOT NULL CHECK (served_model IN ('A', 'B')),
    model_version TEXT NOT NULL,
    status_code INTEGER NOT NULL CHECK (status_code BETWEEN 100 AND 599),
    latency_ms DOUBLE PRECISION NOT NULL CHECK (latency_ms >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_experiment_requests
    ON experiment_requests (experiment_id, model_group, visitor_id);
