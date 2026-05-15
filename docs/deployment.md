# Deployment Guide

## Overview

This guide covers deployment options for the Fraud Detection Framework, from local development to production environments.

## Deployment Options

1. **Local Development** - Docker Compose
2. **Development Server** - Docker Compose with production-like settings
3. **Production** - Kubernetes / Cloud Services

---

## Local Development Deployment

### Prerequisites

- Docker Desktop (Mac/Windows) or Docker Engine (Linux)
- Docker Compose v2.0+
- Git

### Quick Start

1. **Clone the repository**:
```bash
git clone <repository-url>
cd fraud-detection-framework
```

2. **Start all services**:
```bash
docker-compose up -d
```

3. **Wait for services to initialize** (30-60 seconds):
```bash
docker-compose logs -f api
```

4. **Verify services are running**:
```bash
# Check API
curl http://localhost:8000/health

# Check database
docker-compose exec postgres pg_isready -U fraud_user

# Check Kafka
docker-compose exec kafka kafka-broker-api-versions.sh --bootstrap-server localhost:9092
```

5. **Initialize database**:
```bash
# Run migrations
python scripts/manage_migrations.py init

# Or use bash script
./scripts/manage_migrations.sh init
```

### Services Started

| Service | Port | Description |
|---------|------|-------------|
| API | 8000 | FastAPI REST API |
| PostgreSQL | 5432 | Database |
| Kafka | 9092 | Message Queue |
| Zookeeper | 2181 | Kafka coordination |
| Kafka UI | 8080 | Kafka management UI |

### Development Workflow

1. **Make code changes** in `src/`

2. **Restart API** (auto-reload enabled):
```bash
docker-compose restart api
```

3. **View logs**:
```bash
docker-compose logs -f api
```

4. **Run tests**:
```bash
docker-compose exec api pytest tests/
```

5. **Access API documentation**:
- OpenAPI UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

---

## Development Server Deployment

### Enhanced Docker Compose

Use `docker-compose.prod.yml` for production-like local testing:

```bash
docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

**Production-like features**:
- Multiple API replicas (3 instances)
- Nginx load balancer
- Gunicorn + Uvicorn workers
- Health checks and restart policies
- Resource limits

### Configuration

Create `.env` file:

```bash
# Application
APP_ENV=development
DEBUG=false
LOG_LEVEL=INFO

# Database
DATABASE_URL=postgresql+asyncpg://fraud_user:fraud_password@postgres:5432/fraud_detection

# Model
MODEL_PATH=/app/data/models
ACTIVE_MODEL_VERSION=xgboost:v1
FRAUD_THRESHOLD=0.5

# Kafka
KAFKA_BOOTSTRAP_SERVERS=kafka:9092
KAFKA_TOPIC_TRANSACTIONS=transactions
KAFKA_TOPIC_PREDICTIONS=predictions

# API
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4
```

---

## Production Deployment

### Architecture

```
┌─────────────────────────────────────────────┐
│           Load Balancer (Nginx/ALB)         │
└────────────────────┬────────────────────────┘
                     │
        ┌────────────┼────────────┐
        │            │            │
   ┌────▼────┐  ┌────▼────┐  ┌────▼────┐
   │ API #1  │  │ API #2  │  │ API #3  │
   │ (Docker)│  │ (Docker)│  │ (Docker)│
   └────┬────┘  └────┬────┘  └────┬────┘
        │            │            │
        └────────────┼────────────┘
                     │
        ┌────────────┼────────────┐
        │            │            │
   ┌────▼────┐  ┌────▼────┐  ┌────▼────┐
   │PostgreSQL│  │  Kafka  │  │  Redis  │
   │ Primary │  │ Cluster │  │ (Cache) │
   └────┬────┘  └─────────┘  └─────────┘
        │
   ┌────▼────┐
   │PostgreSQL│
   │  Replica │
   └─────────┘
```

### Cloud Deployment Options

#### Option 1: AWS (Recommended)

**Services**:
- **ECS/Fargate** - Container orchestration
- **RDS PostgreSQL** - Managed database
- **MSK (Managed Kafka)** - Message queue
- **Application Load Balancer** - Traffic distribution
- **ElastiCache Redis** - Caching layer (optional)
- **CloudWatch** - Monitoring and logging

**Deployment Steps**:

1. **Create ECR repository**:
```bash
aws ecr create-repository --repository-name fraud-detection-api
```

2. **Build and push Docker image**:
```bash
# Build image
docker build -t fraud-detection-api:latest .

# Tag for ECR
docker tag fraud-detection-api:latest <account>.dkr.ecr.<region>.amazonaws.com/fraud-detection-api:latest

# Push to ECR
docker push <account>.dkr.ecr.<region>.amazonaws.com/fraud-detection-api:latest
```

3. **Create RDS PostgreSQL instance**:
```bash
aws rds create-db-instance \
    --db-instance-identifier fraud-detection-db \
    --db-instance-class db.t3.micro \
    --engine postgres \
    --master-username fraud_user \
    --master-user-password <password> \
    --allocated-storage 20 \
    --vpc-security-group-ids <sg-id>
```

4. **Create MSK (Kafka) cluster**:
```bash
aws kafka create-cluster \
    --cluster-name fraud-detection-kafka \
    --kafka-version 2.8.0 \
    --broker-node-group-info <configuration>
```

5. **Deploy ECS service**:
```bash
aws ecs create-service \
    --cluster fraud-detection \
    --service-name api \
    --task-definition fraud-detection-api:1 \
    --desired-count 3 \
    --launch-type FARGATE
```

#### Option 2: Google Cloud Platform (GCP)

**Services**:
- **Cloud Run** - Serverless containers
- **Cloud SQL** - Managed PostgreSQL
- **Pub/Sub** - Message queue (alternative to Kafka)
- **Cloud Load Balancing** - Traffic distribution
- **Cloud Monitoring** - Monitoring and logging

#### Option 3: Azure

**Services**:
- **AKS (Azure Kubernetes Service)** - Container orchestration
- **Azure Database for PostgreSQL** - Managed database
- **Event Hubs** - Message streaming
- **Application Gateway** - Load balancer
- **Azure Monitor** - Monitoring

---

## Kubernetes Deployment

### Prerequisites

- Kubernetes cluster (EKS, GKE, AKS, or minikube)
- kubectl configured
- Helm (optional, for package management)

### Deployment Files

Create `k8s/` directory with deployment manifests:

**k8s/namespace.yaml**:
```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: fraud-detection
```

**k8s/configmap.yaml**:
```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: api-config
  namespace: fraud-detection
data:
  APP_ENV: "production"
  LOG_LEVEL: "INFO"
  API_HOST: "0.0.0.0"
  API_PORT: "8000"
  API_WORKERS: "4"
```

**k8s/secret.yaml** (base64 encoded):
```yaml
apiVersion: v1
kind: Secret
metadata:
  name: api-secrets
  namespace: fraud-detection
type: Opaque
data:
  DATABASE_URL: <base64-encoded-url>
  KAFKA_BOOTSTRAP_SERVERS: <base64-encoded-servers>
```

**k8s/deployment.yaml**:
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: fraud-detection-api
  namespace: fraud-detection
spec:
  replicas: 3
  selector:
    matchLabels:
      app: fraud-detection-api
  template:
    metadata:
      labels:
        app: fraud-detection-api
    spec:
      containers:
      - name: api
        image: fraud-detection-api:latest
        ports:
        - containerPort: 8000
        envFrom:
        - configMapRef:
            name: api-config
        - secretRef:
            name: api-secrets
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "1Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
```

**k8s/service.yaml**:
```yaml
apiVersion: v1
kind: Service
metadata:
  name: fraud-detection-api
  namespace: fraud-detection
spec:
  selector:
    app: fraud-detection-api
  ports:
  - port: 80
    targetPort: 8000
  type: ClusterIP
```

**k8s/ingress.yaml**:
```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: fraud-detection-api
  namespace: fraud-detection
  annotations:
    nginx.ingress.kubernetes.io/rewrite-target: /
spec:
  rules:
  - host: fraud-detection.example.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: fraud-detection-api
            port:
              number: 80
```

### Deploy to Kubernetes

```bash
# Apply all manifests
kubectl apply -f k8s/

# Check deployment status
kubectl get pods -n fraud-detection

# View logs
kubectl logs -f deployment/fraud-detection-api -n fraud-detection

# Scale deployment
kubectl scale deployment fraud-detection-api --replicas=5 -n fraud-detection
```

---

## Monitoring & Logging

### Health Checks

Configure monitoring for:

1. **Application Health**:
   - Endpoint: `GET /health`
   - Frequency: Every 10 seconds
   - Alert: If unhealthy for 30 seconds

2. **Readiness**:
   - Endpoint: `GET /ready`
   - Frequency: Every 5 seconds
   - Alert: If not ready for 60 seconds

3. **Database Connectivity**:
   - Check: Can execute `SELECT 1`
   - Alert: If connection fails

4. **Model Performance**:
   - Metric: `roc_auc` over time
   - Alert: If drops below 0.95 for 1 hour

### Logging Configuration

**Structured Logging** (JSON format):

```python
{
  "event": "Prediction completed",
  "level": "info",
  "timestamp": "2024-01-15T10:30:00Z",
  "transaction_id": "txn_12345",
  "fraud_probability": 0.85,
  "processing_time_ms": 5.2,
  "model_version": "xgboost:v1"
}
```

**Log Aggregation**:
- Local: Docker Compose logs
- Cloud: CloudWatch (AWS), Stackdriver (GCP), Azure Monitor
- Self-hosted: ELK stack (Elasticsearch, Logstash, Kibana)

### Metrics Collection

**System Metrics**:
- CPU usage
- Memory usage
- Disk I/O
- Network traffic

**Application Metrics**:
- Request latency (p50, p95, p99)
- Request rate (RPS)
- Error rate
- Queue depth (Kafka lag)

**Business Metrics**:
- Fraud detection rate
- False positive rate
- Model drift score

---

## Backup & Disaster Recovery

### Database Backups

**Automated Backups**:
```bash
# AWS RDS - Enable automated backups
aws rds modify-db-instance \
    --db-instance-identifier fraud-detection-db \
    --backup-retention-period 7 \
    --preferred-backup-window 03:00-04:00

# Manual backup
aws rds create-db-snapshot \
    --db-instance-identifier fraud-detection-db \
    --db-snapshot-identifier backup-$(date +%Y%m%d)
```

**Point-in-Time Recovery**:
- RDS: Up to 35 days
- Cloud SQL: Up to 7 days
- Azure Database: Up to 35 days

### Model Artifacts Backup

**S3/Cloud Storage**:
```bash
# Sync models to S3
aws s3 sync data/models s3://fraud-detection-models/production/

# Version models
aws s3 cp data/models/xgboost_v1.joblib \
    s3://fraud-detection-models/production/xgboost_v1_$(date +%Y%m%d).joblib
```

### Disaster Recovery Plan

**RTO (Recovery Time Objective)**: 15 minutes
**RPO (Recovery Point Objective)**: 5 minutes

**Recovery Steps**:
1. Restore database from latest snapshot
2. Deploy new API instances with latest code
3. Verify model artifacts are available
4. Run health checks
5. Route traffic to new instances

---

## Security Considerations

### Network Security

**VPC Configuration**:
- API in public subnet with ALB
- Database in private subnet
- Kafka in private subnet
- Security groups restrict access

**Firewall Rules**:
- Allow: HTTPS (443) to API
- Allow: HTTP (80) to API (redirect to HTTPS)
- Deny: Direct database access
- Deny: Kafka from internet

### Application Security

**Input Validation**:
- Pydantic models validate all inputs
- SQL injection prevention (SQLAlchemy ORM)
- XSS prevention (JSON responses only)

**Authentication** (for production):
```python
# Implement API key authentication
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key")

async def verify_api_key(api_key: str = Depends(api_key_header)):
    if api_key != settings.api_key:
        raise HTTPException(status_code=403)
```

**Data Encryption**:
- Database: Encryption at rest (AES-256)
- Transit: TLS 1.3 for all connections
- Secrets: Use AWS Secrets Manager / Azure Key Vault

### Compliance

**PCI DSS** (if handling real card data):
- Tokenization of card numbers
- Encryption of sensitive data
- Access controls and audit logs
- Regular security scans

**GDPR**:
- Data retention policies (delete after 7 years)
- Right to erasure
- Data minimization (use PCA features)
- Audit trail for all predictions

---

## Performance Tuning

### Database Optimization

**Connection Pooling**:
```python
# SQLAlchemy configuration
engine = create_async_engine(
    DATABASE_URL,
    pool_size=20,
    max_overflow=10,
    pool_pre_ping=True,
)
```

**Query Optimization**:
- Add indexes on frequently queried columns
- Use async queries for non-blocking I/O
- Batch inserts for high-throughput scenarios

### API Optimization

**Gunicorn + Uvicorn**:
```bash
gunicorn src.api.main:app \
    -w 4 \
    -k uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:8000 \
    --timeout 60 \
    --keep-alive 5
```

**Workers Configuration**:
- Formula: `(2 x $num_cores) + 1`
- For 4 cores: 9 workers
- Adjust based on memory and load

### Model Optimization

**Caching**:
```python
# Cache predictions (if appropriate)
from functools import lru_cache

@lru_cache(maxsize=10000)
def predict_cached(transaction_hash: str) -> float:
    # Only cache if transaction is identical
    pass
```

**Batch Inference**:
- Process multiple transactions in single request
- Use batch_predict for throughput
- Reduce per-transaction overhead

---

## Troubleshooting

### Common Issues

**Issue: API returns 503 Service Unavailable**
```bash
# Check if model is loaded
curl http://localhost:8000/ready

# View logs
docker-compose logs api

# Restart API
docker-compose restart api
```

**Issue: Database connection timeout**
```bash
# Check PostgreSQL is running
docker-compose ps postgres

# Check connection
psql -h localhost -U fraud_user -d fraud_detection -c "SELECT 1"

# Restart database
docker-compose restart postgres
```

**Issue: High latency (>100ms)**
```bash
# Check resource usage
docker stats

# Check Kafka lag
docker-compose exec kafka kafka-consumer-groups.sh \
    --bootstrap-server localhost:9092 \
    --describe \
    --group fraud-detection-consumer

# Scale API instances
docker-compose up -d --scale api=3
```

**Issue: Model not found**
```bash
# List available models
ls -la data/models/

# Retrain models
python scripts/train_models.py

# Check registry
cat data/models/registry.json
```

### Log Analysis

```bash
# Search for errors
docker-compose logs api | grep ERROR

# Search for specific transaction
docker-compose logs api | grep "txn_12345"

# Follow logs in real-time
docker-compose logs -f api
```

---

## For Your Thesis

**Chapter 6: Deployment & Operations**

> The fraud detection system is containerized using Docker, enabling consistent deployment across development, staging, and production environments. The Docker Compose configuration orchestrates four primary services: the FastAPI application server, PostgreSQL database for persistent storage, Apache Kafka for real-time message streaming, and Zookeeper for Kafka cluster coordination.
>
> For production deployment, the system supports container orchestration through Kubernetes, with manifests defining deployments, services, ingress controllers, and autoscaling policies. Cloud deployment options include Amazon ECS with Fargate for serverless container management, RDS for managed PostgreSQL, and MSK for managed Kafka clusters. These managed services reduce operational overhead while providing automated backups, monitoring, and scaling capabilities.
>
> The deployment architecture implements defense-in-depth security practices including VPC network isolation, database encryption at rest and in transit, input validation through Pydantic models, and audit logging for compliance. Health checks and readiness probes ensure high availability, with automatic failover and recovery mechanisms maintaining the 99.9% uptime SLA required for financial transaction processing systems.

---

## Summary

| Deployment Type | Best For | Complexity | Cost |
|-----------------|----------|------------|------|
| Docker Compose Local | Development | Low | Free |
| Docker Compose Production | Testing | Medium | Low |
| AWS ECS/Fargate | Production | Medium | Medium |
| GCP Cloud Run | Variable Load | Low | Variable |
| Kubernetes | Enterprise | High | High |

**Recommended Path**:
1. Start with Docker Compose for development
2. Use Docker Compose with production settings for staging
3. Deploy to AWS ECS or Kubernetes for production
