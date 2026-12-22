CREATE TABLE IF NOT EXISTS prediction_logs (
    prediction_id UUID PRIMARY KEY,
    visitor_id UUID NOT NULL,
    model_group CHAR(1) NOT NULL CHECK (model_group IN ('A', 'B')),
    model_version TEXT NOT NULL,
    brand VARCHAR(100) NOT NULL,
    year SMALLINT NOT NULL,
    km_driven INTEGER NOT NULL CHECK (km_driven >= 0),
    fuel VARCHAR(50) NOT NULL,
    transmission VARCHAR(50) NOT NULL,
    predicted_price NUMERIC(12, 2) NOT NULL CHECK (predicted_price >= 0),
    actual_price NUMERIC(12, 2) CHECK (actual_price > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    feedback_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS ix_predictions_version_group
    ON prediction_logs (model_version, model_group);

CREATE INDEX IF NOT EXISTS ix_predictions_visitor
    ON prediction_logs (visitor_id);
