#!/usr/bin/env python3
"""
Transaction Producer — replays IEEE-CIS fraud-detection transactions into Kafka.

Reads the transaction CSV, sorts rows chronologically by TransactionDT,
serializes each row to JSON, and produces messages to the raw_transactions
topic at a configurable replay speed.

The producer connects to Kafka via localhost:29092 (the EXTERNAL listener
defined in docker-compose.yml). Start the infrastructure first:

    docker compose up -d

Usage:
    python transaction_producer.py --csv data/train_transaction.csv
    python transaction_producer.py --csv data/train_transaction.csv --speed 3600 --limit 10000

Speed examples:
    --speed 0      max throughput, no delay (default)
    --speed 1      real-time replay (1 second per TransactionDT second)
    --speed 3600   1 hour of data replayed per second
"""

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from confluent_kafka import Producer


# ── Delivery callback ────────────────────────────────────────────────

def delivery_callback(err, msg):
    """Called once per message to report delivery failure."""
    if err is not None:
        print(
            f"  DELIVERY FAILED [{msg.topic()}:{msg.partition()}]: {err}",
            file=sys.stderr,
        )


# ── Producer factory ─────────────────────────────────────────────────

def create_producer(bootstrap_servers: str) -> Producer:
    """
    Create a Kafka producer configured for reliability and throughput.

    Key settings:
    - acks=all            → message is durable only when ALL in-sync replicas acknowledge
    - enable.idempotence  → prevents duplicates on retry (exactly-once per partition)
    - linger.ms=5         → batches messages for up to 5ms to improve throughput
    - compression.type    → lz4 compresses JSON payloads with minimal CPU overhead
    """
    return Producer({
        "bootstrap.servers": bootstrap_servers,
        "acks": "all",
        "enable.idempotence": True,
        "retries": 5,
        "batch.size": 32768,
        "linger.ms": 5,
        "compression.type": "lz4",
    })


# ── Data loading ──────────────────────────────────────────────────────

def load_transactions(csv_path: str, limit: int | None = None) -> pd.DataFrame:
    """Load the transaction CSV sorted chronologically by TransactionDT."""
    df = pd.read_csv(csv_path)

    required = ["TransactionID", "TransactionDT"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"ERROR: CSV missing required columns: {missing}", file=sys.stderr)
        sys.exit(1)

    df = df.sort_values("TransactionDT").reset_index(drop=True)
    if limit is not None:
        df = df.head(limit)
    return df


# ── Serialization ─────────────────────────────────────────────────────

def row_to_json(row: pd.Series) -> str:
    """
    Serialize a DataFrame row to JSON.

    Handles pandas/numpy quirks:
    - NaN → null  (JSON standard, Spark reads as null)
    - numpy.int64 → int  (json.dumps can't serialize numpy types)
    - numpy.float64 → float
    """
    record = {}
    for col, val in row.items():
        if pd.isna(val):
            record[col] = None
        elif isinstance(val, np.integer):
            record[col] = int(val)
        elif isinstance(val, np.floating):
            record[col] = float(val)
        else:
            record[col] = val
    return json.dumps(record)


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Replay IEEE-CIS transactions into Kafka as a simulated real-time stream.",
    )
    parser.add_argument(
        "--csv", required=True,
        help="Path to the transaction CSV (e.g., data/train_transaction.csv)",
    )
    parser.add_argument(
        "--bootstrap-servers", default="localhost:29092",
        help="Kafka bootstrap servers (default: localhost:29092)",
    )
    parser.add_argument(
        "--topic", default="raw_transactions",
        help="Target Kafka topic (default: raw_transactions)",
    )
    parser.add_argument(
        "--speed", type=float, default=0,
        help="Replay speed multiplier: 0=max, 1=real-time, 3600=1h/s (default: 0)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Maximum number of transactions to produce",
    )
    args = parser.parse_args()

    # ── Load data ────────────────────────────────────────────────
    print(f"Loading {args.csv}...")
    df = load_transactions(args.csv, args.limit)
    total = len(df)
    print(f"  {total:,} transactions loaded (sorted by TransactionDT)\n")

    # ── Create producer ──────────────────────────────────────────
    producer = create_producer(args.bootstrap_servers)
    speed_label = "max" if args.speed == 0 else f"×{args.speed:g}"
    print(f"  Broker:  {args.bootstrap_servers}")
    print(f"  Topic:   {args.topic}")
    print(f"  Speed:   {speed_label}")
    print()

    # ── Replay loop ──────────────────────────────────────────────
    produced = 0
    start_time = time.time()
    prev_dt = None

    try:
        for _, row in df.iterrows():
            # Speed control — sleep proportional to the time gap between
            # consecutive transactions, scaled by the speed multiplier.
            if args.speed > 0 and prev_dt is not None:
                delta = (row["TransactionDT"] - prev_dt) / args.speed
                if delta > 0:
                    time.sleep(delta)
            prev_dt = row["TransactionDT"]

            # Key is unique per transaction — not needed for ordering, but enables
            # deterministic partition assignment and easier debugging (find a
            # specific transaction without scanning all partitions).
            key = str(int(row["TransactionID"]))
            value = row_to_json(row)

            # Produce to Kafka
            try:
                producer.produce(
                    topic=args.topic,
                    key=key.encode("utf-8"),
                    value=value.encode("utf-8"),
                    callback=delivery_callback,
                )
                produced += 1
            except BufferError:
                # Local producer queue full — flush and retry
                producer.flush()
                producer.produce(
                    topic=args.topic,
                    key=key.encode("utf-8"),
                    value=value.encode("utf-8"),
                    callback=delivery_callback,
                )
                produced += 1

            # Trigger delivery callbacks without blocking
            producer.poll(0)

            # Progress log every 10,000 messages
            if produced % 10_000 == 0:
                elapsed = time.time() - start_time
                rate = produced / elapsed if elapsed > 0 else 0
                print(
                    f"  {produced:>8,} / {total:,}"
                    f"  ({produced / total * 100:5.1f}%)"
                    f"  {rate:,.0f} msg/s"
                )

    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")

    # ── Flush remaining messages ─────────────────────────────────
    print("\nFlushing...")
    remaining = producer.flush(timeout=30)
    if remaining > 0:
        print(f"  WARNING: {remaining} messages were not delivered", file=sys.stderr)

    elapsed = time.time() - start_time
    rate = produced / elapsed if elapsed > 0 else 0
    print(f"\nDone: {produced:,} messages in {elapsed:.1f}s ({rate:,.0f} msg/s)")


if __name__ == "__main__":
    main()
