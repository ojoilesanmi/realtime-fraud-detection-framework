# Database Migrations

This directory contains Alembic database migrations for the fraud detection system.

## Overview

Alembic is a lightweight database migration tool for SQLAlchemy. It allows you to:
- Track database schema changes over time
- Upgrade/downgrade database versions
- Auto-generate migrations from model changes
- Maintain consistency across development and production environments

## Directory Structure

```
src/database/
├── alembic/
│   ├── versions/              # Migration scripts
│   │   ├── 001_initial_schema.py  # Initial migration
│   │   └── ...               # Future migrations
│   ├── env.py                # Migration environment configuration
│   └── script.py.mako        # Migration template
├── alembic.ini               # Alembic configuration
└── migrations/               # Migration documentation
```

## Quick Start

### 1. Initialize Database (First Time)

```bash
# Start PostgreSQL container
docker-compose up -d postgres

# Wait for PostgreSQL to be ready
sleep 10

# Run initial migration
python scripts/manage_migrations.py init
```

Or use the bash script:
```bash
./scripts/manage_migrations.sh init
```

### 2. Check Migration Status

```bash
python scripts/manage_migrations.py status
```

### 3. Apply Pending Migrations

```bash
python scripts/manage_migrations.py upgrade
```

## Migration Commands

### Python Script (Cross-Platform)

```bash
# Show current status
python scripts/manage_migrations.py status

# Run all pending migrations
python scripts/manage_migrations.py upgrade

# Rollback last migration
python scripts/manage_migrations.py downgrade

# Create new empty migration
python scripts/manage_migrations.py revision -m "Add user table"

# Auto-generate from model changes
python scripts/manage_migrations.py autogenerate -m "Add new fields"

# Reset database (drop all tables)
python scripts/manage_migrations.py reset
```

### Bash Script (Unix/Linux/Mac)

```bash
# Same commands work with bash script
./scripts/manage_migrations.sh status
./scripts/manage_migrations.sh upgrade
./scripts/manage_migrations.sh downgrade
./scripts/manage_migrations.sh revision -m "Add user table"
./scripts/manage_migrations.sh autogenerate -m "Add new fields"
./scripts/manage_migrations.sh reset
./scripts/manage_migrations.sh init
```

## Creating Migrations

### Method 1: Auto-Generate from Models (Recommended)

When you modify SQLAlchemy models in `src/database/models.py`:

```bash
# Alembic will compare models to database and generate migration
python scripts/manage_migrations.py autogenerate -m "Add transaction amount index"
```

This will:
1. Compare current database state to SQLAlchemy models
2. Generate migration script in `alembic/versions/`
3. Show what changes would be made

**Important**: Always review the auto-generated migration before applying!

### Method 2: Manual Migration

For complex changes that auto-generation can't handle:

```bash
# Create empty migration
python scripts/manage_migrations.py revision -m "Complex data migration"
```

Then edit the generated file in `alembic/versions/`:

```python
"""Complex data migration

Revision ID: 002
Revises: 001
Create Date: 2026-04-26

"""

from alembic import op
import sqlalchemy as sa

# revision identifiers
revision = '002'
down_revision = '001'

def upgrade():
    # Your upgrade logic here
    op.add_column('predictions', sa.Column('new_field', sa.Float(), nullable=True))
    
    # Data migration example
    op.execute("UPDATE predictions SET new_field = 0.0 WHERE new_field IS NULL")

def downgrade():
    # Your downgrade logic here
    op.drop_column('predictions', 'new_field')
```

## Migration Best Practices

### 1. Always Review Auto-Generated Migrations

Before running `upgrade`, check:
- Column types are correct
- Indexes are properly defined
- Foreign key constraints are correct
- No unintended table drops

### 2. Make Migrations Reversible

Always implement both `upgrade()` and `downgrade()`:
- Use `op.create_table()` / `op.drop_table()`
- Use `op.add_column()` / `op.drop_column()`
- Use `op.create_index()` / `op.drop_index()`

### 3. Handle Data Migrations Carefully

For data changes:
```python
def upgrade():
    # Add new column (nullable first)
    op.add_column('predictions', sa.Column('status', sa.String(50), nullable=True))
    
    # Set default values
    op.execute("UPDATE predictions SET status = 'completed' WHERE status IS NULL")
    
    # Make non-nullable
    op.alter_column('predictions', 'status', nullable=False)

def downgrade():
    op.drop_column('predictions', 'status')
```

### 4. Test Migrations

Before applying to production:
```bash
# Test upgrade
python scripts/manage_migrations.py upgrade

# Test downgrade
python scripts/manage_migrations.py downgrade

# Test upgrade again
python scripts/manage_migrations.py upgrade
```

### 5. Never Delete Old Migrations

- Keep all migration files in version control
- Old migrations are needed for new developers
- They're required for downgrade operations

## Database Schema

The initial migration creates these tables:

### experiments
Tracks ML experiments:
- `id` (UUID, PK)
- `name`, `description`
- `model_type`, `hyperparameters` (JSONB)
- `dataset_info` (JSONB)
- `created_at`, `updated_at`

### model_versions
Tracks trained model versions:
- `id` (UUID, PK)
- `experiment_id` (FK)
- `version`, `model_path`
- `metrics` (JSONB), `is_active`
- `created_at`

### predictions
Stores fraud predictions:
- `id` (UUID, PK)
- `transaction_id` (indexed)
- `model_version_id` (FK)
- `features` (JSONB)
- `fraud_probability`, `fraud_prediction` (indexed)
- `confidence_score`, `processing_time_ms`
- `created_at` (indexed)

### shap_explanations
Stores SHAP explanations:
- `id` (UUID, PK)
- `prediction_id` (FK, indexed)
- `base_value`, `shap_values` (JSONB)
- `top_features` (JSONB)
- `explanation_time_ms`
- `created_at`

### evaluation_metrics
Model evaluation results:
- `id` (UUID, PK)
- `model_version_id` (FK)
- `dataset_split` (train/val/test)
- `accuracy`, `precision_score`, `recall_score`
- `f1_score`, `roc_auc`, `pr_auc`
- `confusion_matrix`, `classification_report` (JSONB)
- `created_at`

### streaming_metrics
Real-time streaming stats:
- `id` (UUID, PK)
- `timestamp`
- `transactions_processed`
- `avg_latency_ms`, `p95_latency_ms`, `p99_latency_ms`
- `fraud_rate`, `window_size_seconds`

### adaptive_learning_logs
Online learning updates:
- `id` (UUID, PK)
- `model_type`, `transaction_id`
- `pre_update_prediction`, `post_update_prediction`
- `actual_label`, `model_state` (JSONB)
- `created_at`

## Troubleshooting

### Migration Fails: "relation already exists"

If database was manually created:
```bash
# Stamp database at current version
.venv/bin/alembic stamp 001

# Continue with migrations
python scripts/manage_migrations.py upgrade
```

### Migration Fails: "column already exists"

Auto-generation detected existing column:
1. Review the migration file
2. Remove duplicate column operations
3. Apply manually with `python scripts/manage_migrations.py upgrade`

### Need to Reset Everything

```bash
# Rollback all migrations
python scripts/manage_migrations.py reset

# Re-apply
python scripts/manage_migrations.py upgrade
```

### Connection Errors

Check PostgreSQL is running:
```bash
docker ps | grep fraud_detection_db
docker-compose logs postgres
```

## Environment Variables

Database URL is configured via:
- `DATABASE_URL` environment variable
- Falls back to `src/core/config.py` settings
- Default: `postgresql+asyncpg://fraud_user:fraud_password@localhost:5432/fraud_detection`

## For Your Thesis

**Chapter 3: System Architecture**

> "The fraud detection system uses Alembic for database schema migrations, ensuring consistent database state across development and production environments. The migration framework supports both manual schema changes and auto-generation from SQLAlchemy model definitions.
>
> The initial migration creates six core tables: experiments and model_versions for ML experiment tracking, predictions and shap_explanations for audit logging, evaluation_metrics for model performance tracking, and streaming_metrics and adaptive_learning_logs for real-time system monitoring.
>
> This migration approach enables reproducible deployments and supports rollback operations, critical for production fraud detection systems requiring high availability and data integrity."

**Chapter 5: Deployment & Operations**

> "Database migrations are managed through Alembic, with automated scripts for initialization, upgrade, and rollback operations. The migration system integrates with Docker Compose for consistent development environments, ensuring all team members work with identical database schemas."
