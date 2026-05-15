-- Fraud Detection Framework - Database Initialization Script
-- This script runs automatically when PostgreSQL container starts

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Experiments table - tracks ML experiments
CREATE TABLE IF NOT EXISTS experiments (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name VARCHAR(255) NOT NULL,
    description TEXT,
    model_type VARCHAR(100) NOT NULL,
    hyperparameters JSONB,
    dataset_info JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Model versions table - tracks trained model versions
CREATE TABLE IF NOT EXISTS model_versions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    experiment_id UUID REFERENCES experiments(id) ON DELETE CASCADE,
    version VARCHAR(50) NOT NULL,
    model_path VARCHAR(500) NOT NULL,
    metrics JSONB,
    is_active BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Predictions table - stores all fraud predictions
CREATE TABLE IF NOT EXISTS predictions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    transaction_id VARCHAR(100) NOT NULL,
    model_version_id UUID REFERENCES model_versions(id),
    features JSONB NOT NULL,
    fraud_probability FLOAT NOT NULL,
    fraud_prediction BOOLEAN NOT NULL,
    confidence_score FLOAT,
    processing_time_ms FLOAT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- SHAP Explanations table - stores model explanations
CREATE TABLE IF NOT EXISTS shap_explanations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    prediction_id UUID REFERENCES predictions(id) ON DELETE CASCADE,
    base_value FLOAT NOT NULL,
    shap_values JSONB NOT NULL,
    top_features JSONB,
    explanation_time_ms FLOAT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Evaluation metrics table - stores model evaluation results
CREATE TABLE IF NOT EXISTS evaluation_metrics (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_version_id UUID REFERENCES model_versions(id) ON DELETE CASCADE,
    dataset_split VARCHAR(50) NOT NULL,
    accuracy FLOAT,
    precision_score FLOAT,
    recall_score FLOAT,
    f1_score FLOAT,
    roc_auc FLOAT,
    pr_auc FLOAT,
    confusion_matrix JSONB,
    classification_report JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Streaming metrics table - tracks real-time performance
CREATE TABLE IF NOT EXISTS streaming_metrics (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp TIMESTAMPTZ DEFAULT NOW(),
    transactions_processed INTEGER,
    avg_latency_ms FLOAT,
    p95_latency_ms FLOAT,
    p99_latency_ms FLOAT,
    fraud_rate FLOAT,
    window_size_seconds INTEGER
);

-- Adaptive learning logs - tracks online learning updates
CREATE TABLE IF NOT EXISTS adaptive_learning_logs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_type VARCHAR(100) NOT NULL,
    transaction_id VARCHAR(100),
    pre_update_prediction FLOAT,
    post_update_prediction FLOAT,
    actual_label BOOLEAN,
    model_state JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Create indexes for performance
CREATE INDEX IF NOT EXISTS idx_predictions_transaction_id ON predictions(transaction_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_fraud_prediction ON predictions(fraud_prediction);
CREATE INDEX IF NOT EXISTS idx_predictions_model_version ON predictions(model_version_id);
CREATE INDEX IF NOT EXISTS idx_shap_explanations_prediction_id ON shap_explanations(prediction_id);
CREATE INDEX IF NOT EXISTS idx_evaluation_metrics_model_version ON evaluation_metrics(model_version_id);
CREATE INDEX IF NOT EXISTS idx_streaming_metrics_timestamp ON streaming_metrics(timestamp);
CREATE INDEX IF NOT EXISTS idx_adaptive_logs_created_at ON adaptive_learning_logs(created_at);

-- Grant permissions
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO fraud_user;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO fraud_user;

-- Print success message
DO $$
BEGIN
    RAISE NOTICE 'Database initialization completed successfully!';
END $$;
