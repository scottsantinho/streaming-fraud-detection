#!/usr/bin/env python3
"""
Streaming Fraud Scorer

Reads raw transactions from Kafka, applies feature engineering and preprocessing
to match the training pipeline, scores each transaction with the trained LightGBM
model, and routes results to PostgreSQL tables based on fraud probability.

Pipeline:  Kafka → Parse JSON → Preprocess → Score → Route → PostgreSQL

Run inside the Spark cluster:
    docker exec spark-master spark-submit \
        --master spark://spark-master:7077 \
        /opt/spark/app/streaming_fraud_scorer.py
"""

import json
import os
import time
from functools import partial

import joblib
import numpy as np
import pandas as pd
from prometheus_client import Counter, Gauge, Histogram, start_http_server
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)


# ── Paths (inside Spark container, mounted via docker-compose) ────────

MODEL_PATH = os.environ["MODEL_PATH"]
FEATURE_LIST_PATH = os.environ["FEATURE_LIST_PATH"]
PREPROCESSING_PATH = os.environ["PREPROCESSING_PATH"]
CHECKPOINT_DIR = os.environ["CHECKPOINT_DIR"]


# ── Load ML artifacts at driver startup ───────────────────────────────

print("=== Loading ML artifacts ===")

model = joblib.load(MODEL_PATH)
print(f"  Model: {type(model).__name__}")

with open(FEATURE_LIST_PATH) as f:
    FEATURE_LIST = json.load(f)
print(f"  Features: {len(FEATURE_LIST)}")

with open(PREPROCESSING_PATH) as f:
    PREPROCESSING = json.load(f)
print(f"  Medians: {len(PREPROCESSING['medians'])} features")
print(f"  Encoders: {list(PREPROCESSING['label_encoders'].keys())}")


# ── Configuration ─────────────────────────────────────────────────────

KAFKA_BOOTSTRAP = os.environ["KAFKA_BOOTSTRAP"]
KAFKA_TOPIC = os.environ["KAFKA_TOPIC"]

POSTGRES_URL = "jdbc:postgresql://pgbouncer:5432/{}".format(
    os.environ["POSTGRES_DB"]
)
POSTGRES_PROPS = {
    "user": os.environ["POSTGRES_USER"],
    "password": os.environ["POSTGRES_PASSWORD"],
    "driver": "org.postgresql.Driver",
}

# Routing thresholds (from ml/assets/metrics.json)
T_APPROVE = float(os.environ["FRAUD_THRESHOLD_APPROVE"])
T_REJECT = float(os.environ["FRAUD_THRESHOLD_REJECT"])

METRICS_PORT = int(os.environ["METRICS_PORT"])


# ── Prometheus metrics ────────────────────────────────────────────────

TRANSACTIONS_SCORED = Counter(
    "fraud_scorer_transactions_scored_total",
    "Total number of transactions scored",
)
TRANSACTIONS_APPROVED = Counter(
    "fraud_scorer_approved_total",
    "Transactions routed to approved",
)
TRANSACTIONS_PENDING = Counter(
    "fraud_scorer_pending_total",
    "Transactions routed to pending review",
)
TRANSACTIONS_REJECTED = Counter(
    "fraud_scorer_rejected_total",
    "Transactions routed to rejected",
)
FRAUD_RATE = Gauge(
    "fraud_scorer_fraud_rate",
    "Fraction of transactions above reject threshold in latest batch",
)
BATCH_SIZE = Gauge(
    "fraud_scorer_batch_size",
    "Number of transactions in latest micro-batch",
)
SCORING_DURATION = Histogram(
    "fraud_scorer_scoring_duration_seconds",
    "End-to-end time to process a micro-batch",
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)

# Schema for JDBC writes — matches sql/init_tables.sql
# (id and scored_at are auto-populated by PostgreSQL)
OUTPUT_SCHEMA = StructType([
    StructField("transaction_id", StringType(), False),
    StructField("transaction_amt", DoubleType(), False),
    StructField("product_cd", StringType(), True),
    StructField("card4", StringType(), True),
    StructField("card6", StringType(), True),
    StructField("addr2", DoubleType(), True),
    StructField("fraud_score", DoubleType(), False),
])


# ── Kafka JSON schema ────────────────────────────────────────────────

def build_kafka_schema():
    """
    Build Spark schema for deserializing Kafka JSON messages.

    Only includes columns needed for feature extraction and output tables.
    from_json silently ignores the other ~320 columns in the raw JSON —
    no CPU cost or memory allocation for fields outside this schema.
    """
    fields = [
        # For output tables + feature engineering
        StructField("TransactionID", IntegerType()),
        StructField("TransactionDT", IntegerType()),
        StructField("TransactionAmt", DoubleType()),
        StructField("ProductCD", StringType()),
        StructField("P_emaildomain", StringType()),
        StructField("R_emaildomain", StringType()),
        StructField("card3", DoubleType()),
        StructField("card4", StringType()),
        StructField("card6", StringType()),
        StructField("addr2", DoubleType()),
    ]

    # C, D, V features used by the model
    for feat in FEATURE_LIST:
        if feat.startswith(("C", "D", "V")):
            fields.append(StructField(feat, DoubleType()))

    return StructType(fields)


# ── Preprocessing ─────────────────────────────────────────────────────

def preprocess(pdf, preprocessing=PREPROCESSING, feature_list=FEATURE_LIST):
    """
    Apply the full preprocessing pipeline to a pandas DataFrame,
    matching exactly what was done during model training.

    1. Engineer features (hour, email_mismatch)
    2. Label-encode categoricals (ProductCD, card4, card6)
    3. Impute missing values with training medians
    """
    # ── Feature engineering ──────────────────────────────
    # hour: time-of-day signal (0-23) from the elapsed-seconds column
    pdf["hour"] = ((pdf["TransactionDT"] % 86400) / 3600).astype(int).astype(float)

    # email_mismatch: 1 if sender/receiver email domains differ, null if unknown
    p_email = pdf["P_emaildomain"]
    r_email = pdf["R_emaildomain"]
    pdf["email_mismatch"] = np.where(
        p_email.isna() | r_email.isna(),
        np.nan,
        (p_email != r_email).astype(float),
    )

    # ── Label encoding ───────────────────────────────────
    for col_name, info in preprocessing["label_encoders"].items():
        mapping = {cls: float(i) for i, cls in enumerate(info["classes"])}
        unknown_code = float(len(info["classes"]))  # code that doesn't collide with valid classes
        # Always fill NaN with "MISSING" before mapping, matching training pipeline
        pdf[col_name] = pdf[col_name].fillna("MISSING")
        pdf[col_name] = pdf[col_name].map(mapping).fillna(unknown_code)

    # ── Median imputation ────────────────────────────────
    medians = preprocessing["medians"]
    for feat in feature_list:
        if feat in medians and feat in pdf.columns:
            pdf[feat] = pdf[feat].fillna(medians[feat])

    return pdf


# ── Upsert writer ────────────────────────────────────────────────────

def upsert_to_postgres(spark, pdf, table_name, batch_id):
    """
    Write a pandas DataFrame to PostgreSQL with upsert semantics.

    Uses a temp table + INSERT ... ON CONFLICT DO NOTHING to achieve
    idempotent writes. Duplicate transaction_ids from reprocessed
    batches are silently ignored instead of causing batch failures.
    """
    temp_table = f"_tmp_{table_name}_{batch_id}"

    # Bulk-write to a temporary table via Spark's JDBC batch writer
    spark.createDataFrame(pdf, schema=OUTPUT_SCHEMA).write.jdbc(
        url=POSTGRES_URL,
        table=temp_table,
        mode="overwrite",
        properties=POSTGRES_PROPS,
    )

    # Merge from temp into target, silently skipping duplicates
    columns = "transaction_id, transaction_amt, product_cd, card4, card6, addr2, fraud_score"
    merge_sql = (
        f"INSERT INTO {table_name} ({columns}) "
        f"SELECT {columns} FROM {temp_table} "
        f"ON CONFLICT (transaction_id) DO NOTHING"
    )

    props = spark._jvm.java.util.Properties()
    props.setProperty("user", POSTGRES_PROPS["user"])
    props.setProperty("password", POSTGRES_PROPS["password"])
    conn = spark._jvm.java.sql.DriverManager.getConnection(POSTGRES_URL, props)
    try:
        stmt = conn.createStatement()
        stmt.execute(merge_sql)
        stmt.execute(f"DROP TABLE IF EXISTS {temp_table}")
        stmt.close()
    finally:
        conn.close()


# ── Partition scorer (runs on workers via mapInPandas) ───────────────

def score_partition(partition_iter, model_bc, preprocessing, feature_list):
    """
    mapInPandas UDF: preprocess and score one partition on a worker.

    The broadcast model is deserialized once per executor and reused
    across partitions, avoiding per-batch serialization overhead.
    """
    for pdf in partition_iter:
        if pdf.empty:
            yield pd.DataFrame(columns=[
                "transaction_id", "transaction_amt", "product_cd",
                "card4", "card6", "addr2", "fraud_score",
            ])
            continue

        # Preserve original string values for output
        output = pd.DataFrame({
            "transaction_id": pdf["TransactionID"].astype(str),
            "transaction_amt": pdf["TransactionAmt"],
            "product_cd": pdf["ProductCD"],
            "card4": pdf["card4"],
            "card6": pdf["card6"],
            "addr2": pdf["addr2"],
        })

        # Preprocess and score on worker (not driver)
        pdf = preprocess(pdf, preprocessing=preprocessing, feature_list=feature_list)
        features = pdf[feature_list].values.astype(np.float64)
        output["fraud_score"] = model_bc.value.predict_proba(features)[:, 1]

        yield output


# ── Batch processor ───────────────────────────────────────────────────

def process_batch(batch_df, batch_id):
    """
    Process one micro-batch: distribute scoring across workers,
    then route and write on the driver.

    Uses mapInPandas to push preprocessing + scoring to Spark executors
    (where the broadcast model is cached), then collects the scored
    results back for routing to PostgreSQL and Prometheus metrics.
    """
    if batch_df.isEmpty():
        BATCH_SIZE.set(0)
        return

    batch_start = time.time()
    spark = batch_df.sparkSession

    # ── Distribute scoring across worker partitions ──────
    score_fn = partial(
        score_partition,
        model_bc=model_broadcast,
        preprocessing=PREPROCESSING,
        feature_list=FEATURE_LIST,
    )
    scored_df = batch_df.mapInPandas(score_fn, schema=OUTPUT_SCHEMA)

    # Collect scored results (7 columns, not 76+) to driver
    output = scored_df.toPandas()
    count = len(output)

    if count == 0:
        BATCH_SIZE.set(0)
        return

    # ── Route by threshold and upsert to PostgreSQL ──────
    routing = [
        ("transactions_approved", output["fraud_score"] < T_APPROVE),
        ("transactions_pending_review",
         (output["fraud_score"] >= T_APPROVE) & (output["fraud_score"] < T_REJECT)),
        ("transactions_rejected", output["fraud_score"] >= T_REJECT),
    ]

    counts = {}
    for table_name, mask in routing:
        subset = output.loc[mask]
        counts[table_name] = len(subset)
        if not subset.empty:
            upsert_to_postgres(spark, subset, table_name, batch_id)

    # ── Update Prometheus metrics ───────────────────────
    n_approved = counts["transactions_approved"]
    n_pending = counts["transactions_pending_review"]
    n_rejected = counts["transactions_rejected"]

    TRANSACTIONS_SCORED.inc(count)
    TRANSACTIONS_APPROVED.inc(n_approved)
    TRANSACTIONS_PENDING.inc(n_pending)
    TRANSACTIONS_REJECTED.inc(n_rejected)
    BATCH_SIZE.set(count)
    FRAUD_RATE.set(n_rejected / count)
    SCORING_DURATION.observe(time.time() - batch_start)

    print(
        f"  Batch {batch_id}: {count} scored → "
        f"{n_approved} approved, {n_pending} pending, {n_rejected} rejected"
    )


# ── Entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    spark = SparkSession.builder \
        .appName("FraudScorer") \
        .getOrCreate()

    # Broadcast model to all workers (serialized once, cached on each executor)
    model_broadcast = spark.sparkContext.broadcast(model)

    # Start Prometheus metrics HTTP server on the driver
    start_http_server(METRICS_PORT)
    print(f"  Metrics:    http://localhost:{METRICS_PORT}/metrics")

    schema = build_kafka_schema()

    # ── Read from Kafka ──────────────────────────────────
    raw = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", KAFKA_TOPIC)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", "10000")
        .load()
    )

    # Parse the JSON value column — only fields in the schema are
    # deserialized; the other ~320 columns are silently skipped.
    parsed = (
        raw
        .select(from_json(col("value").cast("string"), schema).alias("data"))
        .select("data.*")
    )

    # ── Start streaming query ────────────────────────────
    print(f"\n=== Starting Fraud Scoring Pipeline ===")
    print(f"  Kafka:      {KAFKA_BOOTSTRAP} / {KAFKA_TOPIC}")
    print(f"  PostgreSQL: {POSTGRES_URL}")
    print(f"  Thresholds: approve < {T_APPROVE}, reject >= {T_REJECT}")
    print(f"  Trigger:    every 5 seconds")
    print()

    query = (
        parsed.writeStream
        .foreachBatch(process_batch)
        .option("checkpointLocation", CHECKPOINT_DIR)
        .trigger(processingTime="5 seconds")
        .start()
    )

    query.awaitTermination()
