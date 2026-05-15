"""Initial migration - Create all fraud detection tables

Revision ID: 001
Revises: 
Create Date: 2026-04-26

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '001'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema - Create all tables."""
    
    # Create experiments table
    op.create_table(
        'experiments',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('model_type', sa.String(100), nullable=False),
        sa.Column('hyperparameters', postgresql.JSONB(), nullable=True),
        sa.Column('dataset_info', postgresql.JSONB(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.func.now(), onupdate=sa.func.now()),
    )
    
    # Create model_versions table
    op.create_table(
        'model_versions',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('experiment_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('experiments.id', ondelete='CASCADE'), nullable=True),
        sa.Column('version', sa.String(50), nullable=False),
        sa.Column('model_path', sa.String(500), nullable=False),
        sa.Column('metrics', postgresql.JSONB(), nullable=True),
        sa.Column('is_active', sa.Boolean(), default=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    
    # Create predictions table
    op.create_table(
        'predictions',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('transaction_id', sa.String(100), nullable=False),
        sa.Column('model_version_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('model_versions.id'), nullable=True),
        sa.Column('features', postgresql.JSONB(), nullable=False),
        sa.Column('fraud_probability', sa.Float(), nullable=False),
        sa.Column('fraud_prediction', sa.Boolean(), nullable=False),
        sa.Column('confidence_score', sa.Float(), nullable=True),
        sa.Column('processing_time_ms', sa.Float(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    
    # Create indexes for predictions table
    op.create_index('idx_predictions_transaction_id', 'predictions', ['transaction_id'])
    op.create_index('idx_predictions_created_at', 'predictions', ['created_at'])
    op.create_index('idx_predictions_fraud_prediction', 'predictions', ['fraud_prediction'])
    
    # Create shap_explanations table
    op.create_table(
        'shap_explanations',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('prediction_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('predictions.id', ondelete='CASCADE'), nullable=False),
        sa.Column('base_value', sa.Float(), nullable=False),
        sa.Column('shap_values', postgresql.JSONB(), nullable=False),
        sa.Column('top_features', postgresql.JSONB(), nullable=True),
        sa.Column('explanation_time_ms', sa.Float(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    
    # Create index for shap_explanations
    op.create_index('idx_shap_explanations_prediction_id', 'shap_explanations', ['prediction_id'])
    
    # Create evaluation_metrics table
    op.create_table(
        'evaluation_metrics',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('model_version_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('model_versions.id', ondelete='CASCADE'), nullable=False),
        sa.Column('dataset_split', sa.String(50), nullable=False),  # train, validation, test
        sa.Column('accuracy', sa.Float(), nullable=True),
        sa.Column('precision_score', sa.Float(), nullable=True),
        sa.Column('recall_score', sa.Float(), nullable=True),
        sa.Column('f1_score', sa.Float(), nullable=True),
        sa.Column('roc_auc', sa.Float(), nullable=True),
        sa.Column('pr_auc', sa.Float(), nullable=True),
        sa.Column('confusion_matrix', postgresql.JSONB(), nullable=True),
        sa.Column('classification_report', postgresql.JSONB(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    
    # Create streaming_metrics table
    op.create_table(
        'streaming_metrics',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('timestamp', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('transactions_processed', sa.Integer(), nullable=True),
        sa.Column('avg_latency_ms', sa.Float(), nullable=True),
        sa.Column('p95_latency_ms', sa.Float(), nullable=True),
        sa.Column('p99_latency_ms', sa.Float(), nullable=True),
        sa.Column('fraud_rate', sa.Float(), nullable=True),
        sa.Column('window_size_seconds', sa.Integer(), nullable=True),
    )
    
    # Create adaptive_learning_logs table
    op.create_table(
        'adaptive_learning_logs',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('model_type', sa.String(100), nullable=False),
        sa.Column('transaction_id', sa.String(100), nullable=True),
        sa.Column('pre_update_prediction', sa.Float(), nullable=True),
        sa.Column('post_update_prediction', sa.Float(), nullable=True),
        sa.Column('actual_label', sa.Boolean(), nullable=True),
        sa.Column('model_state', postgresql.JSONB(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
    )


def downgrade() -> None:
    """Downgrade schema - Drop all tables."""
    
    # Drop tables in reverse order of dependencies
    op.drop_table('adaptive_learning_logs')
    op.drop_table('streaming_metrics')
    op.drop_table('evaluation_metrics')
    op.drop_table('shap_explanations')
    op.drop_table('predictions')
    op.drop_table('model_versions')
    op.drop_table('experiments')
