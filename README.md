# Real-Time Fraud Detection Pipeline

An end-to-end fraud detection system that scores transactions in real time. A LightGBM model trained on the IEEE-CIS dataset feeds into a Spark Structured Streaming pipeline, which reads from Kafka, scores each transaction, and routes it to one of three PostgreSQL tables based on fraud probability. Prometheus and Grafana sit on top for monitoring and alerting.

The whole stack runs in Docker Compose.

![Architecture Diagram](assets/architecture_diagram.png)

---

## Why This Project Exists

I wanted to build something that connects the dots between training a model in a notebook and actually running it against a live stream of data. I believe the most instructive part of ML is what happens after the notebook: getting a model to run against a live stream and seeing where things break.

The goal was to simulate what a fraud team would operate in production: a model that scores transactions as they arrive, routes them into approve/review/reject buckets, and exposes enough metrics to know when something goes wrong. I tried to make every component talk to the next so we can observe the full pipeline through Grafana dashboards.

---

## How It Works

Transactions flow through the pipeline in five stages:

```
CSV Dataset ──▶ Kafka Producer ──▶ Kafka Topic ──▶ Spark Scorer ──▶ PostgreSQL
                                                        │
                                                        ▼
                                                   Prometheus ──▶ Grafana
```

1. A **Kafka producer** replays the IEEE-CIS dataset as a stream of JSON messages, simulating real-time transaction ingestion
2. **Spark Structured Streaming** reads from the Kafka topic in 5-second micro-batches
3. Each batch goes through feature engineering, label encoding, and median imputation: exactly matching what the model was trained on
4. **LightGBM** scores every transaction, producing a fraud probability between 0 and 1
5. Transactions are routed to one of three **PostgreSQL** tables based on their score
6. **Prometheus** scrapes custom metrics (fraud rate, latency, batch size) and **Grafana** visualizes them with alerting rules

---

## The ML Model: From Raw Data to Fraud Scores

I'm not a data scientist or a machine learning engineer. Even though I currently work in data engineering, my Master of Science program included a solid ML curriculum, and this project was a good excuse to revisit that training. It had been a while since I'd done a full ML workflow from EDA to model evaluation, and I wanted to go through the entire process again. The fraud detection use case gave me a reason to: the model is what drives the pipeline, so it had to be built first. That said, the ML phase is not the main focus of the project: the streaming infrastructure is.

This section walks through the thinking behind the model, in the order it was built. The three notebooks in `ml/` cover each step in detail.

### Understanding the Data (`ml/1_eda.ipynb`)

The dataset comes from the [IEEE-CIS Fraud Detection competition](https://www.kaggle.com/c/ieee-fraud-detection) on Kaggle: 590K transactions with 434 features and a 3.5% fraud rate.

The first thing to understand is the class imbalance. With only 3.5% of transactions being fraudulent, a model that blindly approves everything would be "96.5% accurate." Accuracy is meaningless here. This is why the entire evaluation strategy is built around AUC-ROC and Precision-Recall curves instead.

The EDA revealed a few things that shaped the rest of the project:

- The **V-features** (V1–V339) are anonymized and many have 70%+ null rates. Some are still useful, but most are noise.
- **Identity data** (device type, browser, OS) covers only ~24% of transactions. That's not enough to rely on for real-time scoring, so identity features were dropped entirely.
- **Time-of-day** and **email domain mismatches** showed clear fraud signals worth engineering into features.

### Selecting Features (`ml/2_feature_selection.ipynb`)

Starting from 434 raw columns, the goal was to find a compact set of features that the model could use and that Spark could compute in a micro-batch. That second constraint is important: if a feature requires looking at historical aggregates or joining across tables that aren't available at scoring time, it can't be used in production.

Two complementary ranking methods were used:

- **Mutual Information**: measures non-linear dependency between each feature and the fraud label. Good at finding individual signals.
- **XGBoost feature importance**: captures interaction effects between features. Good at finding features that are weak alone but strong in combination.

The top 50 from each method were merged, plus 5 domain features forced in (TransactionAmt, ProductCD, card4, card6, hour). After deduplication, we get **76 features**.

For preprocessing, the choices were straightforward:

- **Label encoding** for categoricals (`ProductCD`, `card4`, `card6`). Tree-based models don't need one-hot encoding, and one-hot on 76+ features would explode dimensionality.
- **Median imputation** for numerical nulls (including `C1`–`C14`). Mean would be skewed by outliers in transaction amounts.
- Two **engineered features**: `hour` (time of day from TransactionDT) and `email_mismatch` (binary flag when sender and receiver email domains differ).

All of this is exported to `ml/assets/preprocessing.json`: the contract between training and scoring. Spark applies the exact same transformations at runtime.

### Training and Threshold Tuning (`ml/3_model_training.ipynb`)

**Why LightGBM over XGBoost?** Both were compared with 5-fold stratified cross-validation. LightGBM matched XGBoost on AUC-ROC while training faster and using less memory. The memory advantage matters because the model gets loaded into Spark executors: a lighter model means less overhead per worker. LightGBM also handles categorical features natively, which simplifies the preprocessing pipeline.

The model was validated on a **time-based 80/20 holdout split** (not a random split). In fraud detection, we are always predicting the future from the past, so temporal validation gives a more honest performance estimate. The holdout AUC-ROC came in at **0.8779**.

**Handling class imbalance** was done through `scale_pos_weight=27.46` (the ratio of legitimate to fraudulent transactions). This tells the model to penalize a missed fraud 27x more than a false alarm. Simpler and safer than oversampling techniques like SMOTE, which can introduce synthetic data leakage.

**Threshold tuning** is where the model becomes a business tool. A single threshold would force a binary approve/reject decision. Instead, two thresholds create three routing tiers:

| Routing Tier | Score Range | Precision | Recall | Traffic Share |
|---|---|---|---|---|
| **Approve** | < 0.2 | - | 88.4% fraud caught | ~61% |
| **Pending Review** | 0.2 – 0.8 | - | - | ~35% |
| **Reject** | >= 0.8 | 44.7% | 47.1% | ~4% |

The thresholds were chosen using a cost model built on three assumptions:

- We assume missing a fraud costs **3x the transaction amount** (chargebacks + penalties)
- We assume blocking a legitimate customer costs **5x their lifetime value** (churn risk)
- We assume manual review costs **$5 per transaction**

These are postulates, not measured values. They exist so we can reason about the tradeoffs quantitatively and compare threshold candidates against each other. In a real deployment, these numbers would come from the business.

The 0.2 threshold is set low to catch 88% of fraud before it reaches auto-approve. The 0.8 threshold is set high so that auto-rejected transactions have a reasonable precision: we don't want to block real customers automatically.

### Exported Artifacts

Everything the streaming pipeline needs lives in `ml/assets/`:

| File | What It Contains |
|---|---|
| `model.joblib` | Trained LightGBM classifier (300 trees, max_depth=6) |
| `feature_list.json` | Ordered list of 76 feature names: the model's input contract |
| `preprocessing.json` | Median values for imputation + label encoder mappings |
| `metrics.json` | Performance metrics, thresholds, cost analysis results |

---

## Infrastructure

### Why These Technologies?

| Component | Choice | Why |
|---|---|---|
| Message queue | **Kafka (KRaft)** | Durable replay (can reprocess data if Spark restarts), distributed, and KRaft removes the Zookeeper dependency |
| Streaming engine | **Spark Structured Streaming** | Fault-tolerant micro-batching with built-in Kafka integration. The `foreachBatch` API makes multi-output routing straightforward |
| Database | **PostgreSQL** | ACID guarantees, JDBC driver ships with Spark, simple SQL for querying routed transactions |
| Serialization | **JSON** (not Avro) | No schema evolution needed: we're replaying a static dataset. JSON is easier to debug with `kafka-console-consumer` |
| Monitoring | **Prometheus + Grafana** | Industry standard, native time-series support, and Grafana's alerting integrates with the Prometheus scrape targets already needed for Kafka and Spark |
| Scoring | **mapInPandas inside foreachBatch** | LightGBM's `predict_proba` runs on each partition via `mapInPandas`, distributing scoring across workers while keeping the vectorized numpy advantage over row-level UDFs |
| DB writes | **JDBC via PgBouncer + upsert** | Writes go through PgBouncer for connection pooling. Each batch uses a temp table + `INSERT ... ON CONFLICT DO NOTHING` for idempotent writes |

### Docker Compose Stack

![Docker Containers](assets/docker-containers.png)

The `docker-compose.yml` brings up 12 containers on a single `fraud-net` bridge network:

| Service | Image | Port | Role |
|---|---|---|---|
| `kafka-1` | apache/kafka:4.0.0 | 29092 | Broker + controller (KRaft node 0) |
| `kafka-2` | apache/kafka:4.0.0 | 29093 | Broker + controller (KRaft node 1) |
| `kafka-controller` | apache/kafka:4.0.0 | - | Controller only (KRaft node 2, quorum tiebreaker) |
| `kafka-init` | apache/kafka:4.0.0 | - | One-shot job: creates `raw_transactions` topic |
| `postgres` | postgres:18 | 5433 | Stores routed transactions (3 tables) |
| `pgbouncer` | edoburu/pgbouncer:v1.25.1-p0 | 6432 | JDBC connection pool (transaction mode) |
| `spark-master` | Custom (see `spark/Dockerfile`) | 8080, 7077 | Runs the streaming scorer driver |
| `spark-worker-1` | Custom | - | Executor node |
| `spark-worker-2` | Custom | - | Executor node |
| `kafka-exporter` | danielqsj/kafka-exporter:v1.9.0 | 9308 | Exposes Kafka metrics to Prometheus |
| `prometheus` | prom/prometheus:v3.10.0 | 9090 | Scrapes and stores time-series metrics |
| `grafana` | grafana/grafana:12.4.1 | 3000 | Dashboards and alerting |

The Spark image adds ML dependencies on top of the official Apache Spark image:

```dockerfile
FROM apache/spark:4.0.0-python3
USER root
RUN pip install --no-cache-dir \
    joblib==1.5.3 \
    lightgbm==4.6.0 \
    prometheus_client==0.24.1 \
    pandas==2.2.3 \
    numpy==2.2.6 \
    scikit-learn==1.6.1 \
    scipy==1.15.3 \
    pyarrow==19.0.1
RUN mkdir -p /opt/spark/checkpoints && chown spark:spark /opt/spark/checkpoints
USER spark
```

Health checks and `depends_on` conditions ensure services start in the right order: Kafka brokers must be healthy before Spark or the topic init job runs, and PostgreSQL must be ready before Spark attempts JDBC writes.

### PostgreSQL Schema

Three output tables share the same schema, differentiated by routing logic:

- `transactions_approved`: fraud score < 0.2
- `transactions_pending_review`: fraud score between 0.2 and 0.8
- `transactions_rejected`: fraud score >= 0.8

Each table stores the transaction ID, amount, card metadata, fraud score, and a `scored_at` timestamp. Indexes on `scored_at` and `transaction_id` support the most common query patterns.

The schema is defined in `sql/init_tables.sql` and auto-executed on first container start via PostgreSQL's `/docker-entrypoint-initdb.d/` mechanism.

---

## The Kafka Producer

The producer (`kafka/producers/transaction_producer.py`) replays the IEEE-CIS CSV dataset into Kafka as a simulated real-time stream. Each row is serialized to JSON and published to the `raw_transactions` topic, sorted by `TransactionDT` to preserve chronological order.

Ideally, we would replay `test_transaction.csv` (the Kaggle test set, no `isFraud` labels) to better simulate production where ground truth is unknown. However, the test set ended up being too few records for a meaningful streaming demo, so we decided to replay `train_transaction.csv` instead for enough volume to properly exercise the pipeline.

```bash
python kafka/producers/transaction_producer.py \
  --csv data/train_transaction.csv \
  --bootstrap-servers localhost:29092 \
  --topic raw_transactions \
  --speed 3600 \
  --limit 100000
```

The `--speed` flag controls replay rate: `0` for maximum throughput, `1` for real-time, `3600` to compress one hour of transaction time into one second. This makes demos practical: we don't want to wait hours for the dataset to replay.

**Producer reliability settings:**

- `acks=all`: a message is only durable when all in-sync replicas acknowledge it
- `enable.idempotence=True`: prevents duplicates on retry
- `compression.type=lz4`: compresses JSON payloads for better throughput
- `retries=5` with `linger.ms=5`: batches messages for efficiency while retrying failures

Why `confluent-kafka` instead of `kafka-python`? It wraps librdkafka (C library), which is significantly faster and actively maintained. `kafka-python` is effectively abandoned.

---

## The Spark Streaming Pipeline

![Spark Master](assets/spark-master.png)

This is the core of the project: `spark/streaming_fraud_scorer.py`. It reads from Kafka, applies the same preprocessing as training, scores with LightGBM, and routes results to PostgreSQL.

### Startup

At startup, the driver loads the three ML artifacts and broadcasts the model to all workers:

```python
model = joblib.load(MODEL_PATH)
model_broadcast = spark.sparkContext.broadcast(model)
```

Broadcasting means the model is serialized once and cached on each executor. Workers don't reload from disk on every batch.

### Processing Flow

Each micro-batch (every 5 seconds) goes through this pipeline inside `foreachBatch`:

1. **Deserialize**: JSON messages from Kafka are parsed against an explicit schema (only the 76 needed fields, not all 434)
2. **Feature engineering**: compute `hour` from TransactionDT, compute `email_mismatch` from P/R email domains
3. **Label encoding**: apply the same encoder mappings from `preprocessing.json` (handles unseen categories by defaulting to 0.0)
4. **Median imputation**: fill nulls with the exact medians computed during training
5. **Score**: `mapInPandas` pushes preprocessing and scoring to Spark workers, where the broadcast model runs `predict_proba` per partition
6. **Route**: scored results are collected back to the driver, filtered by threshold, and written to PostgreSQL via temp table + upsert through PgBouncer

### Why foreachBatch?

Spark Structured Streaming offers two main output patterns: `foreachBatch` (get a static DataFrame per micro-batch) and continuous sinks. `foreachBatch` was the right choice here because:

- It allows **multi-output writes**: three different PostgreSQL tables from one stream
- It gives access to **pandas/numpy** for efficient ML scoring via `mapInPandas` (distributed across workers, not collected to driver)
- It integrates naturally with **Prometheus metrics** (update counters after each batch)

### Checkpointing and Fault Tolerance

Spark's checkpointing mechanism tracks Kafka offsets so the stream can resume from the last committed position after a crash or restart. The scorer provides **at-least-once** delivery from Kafka: if a crash occurs after writing to PostgreSQL but before committing offsets, the batch will be reprocessed. Deduplication is handled at the database layer: each batch writes to a temporary table, then merges into the target table using `INSERT ... ON CONFLICT (transaction_id) DO NOTHING`. This ensures that reprocessed batches do not produce duplicate rows, achieving effectively-once delivery semantics. The streaming checkpoint directory is persisted via a Docker volume to avoid re-reading from the beginning on container recreation.

---

## Observability

### Prometheus Metrics

The scoring pipeline exposes custom metrics via `prometheus_client` on port 8000:

| Metric | Type | What It Tracks |
|---|---|---|
| `fraud_scorer_transactions_scored_total` | Counter | Total transactions processed |
| `fraud_scorer_approved_total` | Counter | Transactions routed to approved |
| `fraud_scorer_pending_total` | Counter | Transactions routed to pending review |
| `fraud_scorer_rejected_total` | Counter | Transactions routed to rejected |
| `fraud_scorer_batch_size` | Gauge | Number of transactions in the latest micro-batch |
| `fraud_scorer_fraud_rate` | Gauge | Rejection rate in the latest batch |
| `fraud_scorer_scoring_duration_seconds` | Histogram | End-to-end batch processing latency (p50/p95/p99) |

Prometheus also scrapes the Kafka exporter (consumer lag, broker health) and Spark's built-in metrics endpoint.

### Grafana Dashboard

![Grafana Dashboard](assets/grafana-dashboard.png)

The provisioned dashboard (`monitoring/grafana/provisioning/dashboards/pipeline-health.json`) is organized into four rows:

- **Infrastructure Health**: Kafka broker count, Prometheus targets up, topic partitions, total transactions scored
- **Kafka Throughput**: message production rate, consumer lag over time, partition overview
- **Fraud Scoring**: approved/pending/rejected counts, fraud rate gauge
- **Performance**: scoring latency percentiles (p50/p95/p99), batch size over time

### Alerting Rules

Three alert rules are configured in Grafana, provisioned via `monitoring/grafana/provisioning/alerting/rules.yaml`:

| Alert | Condition | Severity | What It Means |
|---|---|---|---|
| **Consumer Lag Spike** | `sum(kafka_consumergroup_lag) > 100` for 30s | Warning | Spark scorer may be down or falling behind the producer |
| **Fraud Rate Anomaly** | `fraud_scorer_fraud_rate > 0.05` for 1m | Critical | Rejection rate exceeds the expected ~3.6% baseline: possible model drift or anomalous input |
| **Scoring Latency High** | p95 latency > 5s for 1m | Warning | Micro-batch processing is degraded: check executor health |

### Testing the Alerts

Since the infrastructure is fully self-contained, alerts won't fire on their own during normal operation. To verify they work:

**Kill a Kafka broker:**
```bash
docker stop kafka-2
# Consumer lag spikes → alert fires
# Wait 30s, then: docker start kafka-2
# Kafka rebalances, lag recovers, alert resolves
```

**Pause the Spark scorer:**
```bash
docker exec spark-master pkill -f streaming_fraud_scorer
# Producer keeps pushing, messages pile up in Kafka
# Consumer lag climbs → alert fires
# Restart the scorer to catch up from checkpoint
```

---

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.10+ (for the Kafka producer)
- ~4 GB of free RAM (Spark workers + Kafka brokers)

### 1. Clone and Configure

```bash
git clone https://github.com/scottsantinho/fraud-analysis.git
cd fraud-analysis
cp .env.example .env   # Edit with your own passwords
```

### 2. Download the Dataset

Download the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/c/ieee-fraud-detection/data) from Kaggle and place the CSV files in `data/`:

```
data/
├── train_transaction.csv
├── train_identity.csv
├── test_transaction.csv
├── test_identity.csv
└── sample_submission.csv
```

### 3. Start the Infrastructure

```bash
docker compose up -d
```

Wait for all services to be healthy:

```bash
docker compose ps
```

### 4. Run the Kafka Producer

```bash
pip install confluent-kafka pandas
python kafka/producers/transaction_producer.py \
  --csv data/train_transaction.csv \
  --speed 3600
```

### 5. Start the Spark Scorer

```bash
docker exec spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  /opt/spark/app/streaming_fraud_scorer.py
```

### 6. Watch It Work

| UI | URL |
|---|---|
| Grafana | [localhost:3000](http://localhost:3000) |
| Spark Master | [localhost:8080](http://localhost:8080) |
| Prometheus | [localhost:9090](http://localhost:9090) |

Query the routed transactions:

```bash
docker exec postgres-fraud psql -U fraud_user -d fraud_db \
  -c "SELECT COUNT(*) FROM transactions_approved;"
```

---

## Repository Structure

```
fraud-analysis/
├── assets/                            # Screenshots and diagrams
│   ├── architecture_diagram.png       # Pipeline architecture overview
│   ├── docker-containers.png          # Docker Compose services
│   ├── grafana-dashboard.png          # Grafana dashboard screenshot
│   └── spark-master.png              # Spark Master UI screenshot
│
├── data/                              # IEEE-CIS dataset (not committed)
│   ├── train_transaction.csv
│   └── train_identity.csv
│
├── ml/                                # Machine learning (offline)
│   ├── 1_eda.ipynb                    # Exploratory data analysis
│   ├── 2_feature_selection.ipynb      # Feature ranking and selection
│   ├── 3_model_training.ipynb         # Model comparison, training, threshold tuning
│   └── assets/                        # Exported artifacts
│       ├── model.joblib               # Trained LightGBM classifier
│       ├── feature_list.json          # 76 features (model input contract)
│       ├── preprocessing.json         # Medians + label encoder mappings
│       └── metrics.json               # Performance metrics and thresholds
│
├── kafka/
│   └── producers/
│       └── transaction_producer.py    # CSV replay → Kafka stream
│
├── spark/
│   ├── Dockerfile                     # Apache Spark + ML libraries
│   ├── streaming_fraud_scorer.py      # Core scoring pipeline
│   └── conf/
│       └── spark-defaults.conf        # Kafka + PostgreSQL packages
│
├── sql/
│   └── init_tables.sql                # 3 output tables + indexes
│
├── monitoring/
│   ├── prometheus.yml                 # Scrape configuration
│   └── grafana/
│       └── provisioning/
│           ├── datasources/
│           │   └── datasource.yml     # Prometheus → Grafana connection
│           ├── dashboards/
│           │   ├── dashboard.yml      # Dashboard provisioning config
│           │   └── pipeline-health.json # Pipeline health dashboard
│           └── alerting/
│               └── rules.yaml         # Alert rules (lag, fraud rate, latency)
│
├── tests/
│   ├── __init__.py
│   └── test_preprocessing.py          # Unit tests for the preprocessing pipeline
│
├── .env.example                       # Environment variable template
├── .gitignore
├── docker-compose.yml                 # Full infrastructure stack (12 services)
├── requirements.txt                   # Python dependencies (producer + notebooks)
└── README.md
```

---

## Tech Stack

| Layer | Technology | Version |
|---|---|---|
| ML Training | LightGBM, scikit-learn, XGBoost | 4.6.0, 1.8.0, 3.2.0 |
| Streaming | Apache Spark (Structured Streaming) | 4.0 |
| Message Queue | Apache Kafka (KRaft mode) | 4.0 |
| Database | PostgreSQL | 18 |
| Monitoring | Prometheus | 3.10.0 |
| Dashboards | Grafana | 12.4.1 |
| Infrastructure | Docker Compose | - |
| Language | Python | 3.10+ |

---

## License

MIT License

Copyright (c) 2025-2026 Scott Santinho

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

---

## Creator

**Scott Santinho**

README written with assistance from Claude Opus 4.6.
