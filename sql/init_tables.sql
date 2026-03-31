-- ============================================================
-- Fraud Detection Pipeline — Output Tables
-- Auto-executed on first PostgreSQL container start via
-- /docker-entrypoint-initdb.d/
-- ============================================================

-- Transactions the model considers legitimate (score < 0.2)
CREATE TABLE IF NOT EXISTS transactions_approved (
    id              SERIAL PRIMARY KEY,
    transaction_id  VARCHAR(20)  NOT NULL,
    transaction_amt DOUBLE PRECISION NOT NULL,
    product_cd      VARCHAR(5),
    card4           VARCHAR(20),
    card6           VARCHAR(20),
    addr2           DOUBLE PRECISION,
    fraud_score     DOUBLE PRECISION NOT NULL,
    scored_at       TIMESTAMP DEFAULT NOW()
);

-- Transactions needing human review (0.2 <= score < 0.8)
CREATE TABLE IF NOT EXISTS transactions_pending_review (
    id              SERIAL PRIMARY KEY,
    transaction_id  VARCHAR(20)  NOT NULL,
    transaction_amt DOUBLE PRECISION NOT NULL,
    product_cd      VARCHAR(5),
    card4           VARCHAR(20),
    card6           VARCHAR(20),
    addr2           DOUBLE PRECISION,
    fraud_score     DOUBLE PRECISION NOT NULL,
    scored_at       TIMESTAMP DEFAULT NOW()
);

-- Transactions flagged as fraud (score >= 0.8)
CREATE TABLE IF NOT EXISTS transactions_rejected (
    id              SERIAL PRIMARY KEY,
    transaction_id  VARCHAR(20)  NOT NULL,
    transaction_amt DOUBLE PRECISION NOT NULL,
    product_cd      VARCHAR(5),
    card4           VARCHAR(20),
    card6           VARCHAR(20),
    addr2           DOUBLE PRECISION,
    fraud_score     DOUBLE PRECISION NOT NULL,
    scored_at       TIMESTAMP DEFAULT NOW()
);

-- Unique constraints on transaction_id to enable idempotent writes
-- (at-least-once delivery from Spark foreachBatch may produce retries)
ALTER TABLE transactions_approved ADD CONSTRAINT uq_approved_txn_id UNIQUE (transaction_id);
ALTER TABLE transactions_pending_review ADD CONSTRAINT uq_pending_txn_id UNIQUE (transaction_id);
ALTER TABLE transactions_rejected ADD CONSTRAINT uq_rejected_txn_id UNIQUE (transaction_id);

-- Indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_approved_scored_at   ON transactions_approved   (scored_at);
CREATE INDEX IF NOT EXISTS idx_pending_scored_at    ON transactions_pending_review (scored_at);
CREATE INDEX IF NOT EXISTS idx_rejected_scored_at   ON transactions_rejected   (scored_at);
