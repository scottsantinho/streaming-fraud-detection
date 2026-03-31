"""
Integration tests for the upsert write logic.

Verifies that the temp-table + INSERT ... ON CONFLICT DO NOTHING pattern
handles duplicate transaction_ids correctly: duplicates are silently dropped,
non-duplicates are inserted, and no batch-level failures occur.

Requires a running PostgreSQL instance with the fraud schema.
Run with: pytest tests/test_upsert.py -v -m integration

To start the database:
    docker compose up -d postgres
"""

import os

import psycopg2
import pytest

# ── Skip entire module if PostgreSQL is not reachable ────────────

POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.environ.get("POSTGRES_PORT", "5433")
POSTGRES_DB = os.environ.get("POSTGRES_DB", "fraud_db")
POSTGRES_USER = os.environ.get("POSTGRES_USER", "fraud_user")
POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "changeme")

DSN = (
    f"host={POSTGRES_HOST} port={POSTGRES_PORT} dbname={POSTGRES_DB} "
    f"user={POSTGRES_USER} password={POSTGRES_PASSWORD}"
)


def _pg_is_reachable():
    try:
        conn = psycopg2.connect(DSN, connect_timeout=3)
        conn.close()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.integration
skip_if_no_pg = pytest.mark.skipif(
    not _pg_is_reachable(),
    reason=f"PostgreSQL not reachable at {POSTGRES_HOST}:{POSTGRES_PORT}",
)


# ── Test table setup ─────────────────────────────────────────────

TABLE = "transactions_approved"
COLUMNS = (
    "transaction_id, transaction_amt, product_cd, card4, card6, addr2, fraud_score"
)


@pytest.fixture(autouse=True)
def _clean_table():
    """Truncate the test table before and after each test."""
    conn = psycopg2.connect(DSN)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute(f"TRUNCATE {TABLE} RESTART IDENTITY")
    cur.close()
    conn.close()

    yield

    conn = psycopg2.connect(DSN)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute(f"TRUNCATE {TABLE} RESTART IDENTITY")
    cur.close()
    conn.close()


def _insert_row(cur, txn_id, amount=100.0, score=0.05):
    """Insert a single row into the test table."""
    cur.execute(
        f"INSERT INTO {TABLE} ({COLUMNS}) VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (txn_id, amount, "W", "visa", "debit", 87.0, score),
    )


def _upsert_row(cur, txn_id, amount=100.0, score=0.05):
    """Insert with ON CONFLICT DO NOTHING (same pattern as the scorer)."""
    cur.execute(
        f"INSERT INTO {TABLE} ({COLUMNS}) VALUES (%s, %s, %s, %s, %s, %s, %s) "
        f"ON CONFLICT (transaction_id) DO NOTHING",
        (txn_id, amount, "W", "visa", "debit", 87.0, score),
    )


def _count_rows(cur, txn_id=None):
    """Count rows, optionally filtered by transaction_id."""
    if txn_id:
        cur.execute(f"SELECT COUNT(*) FROM {TABLE} WHERE transaction_id = %s", (txn_id,))
    else:
        cur.execute(f"SELECT COUNT(*) FROM {TABLE}")
    return cur.fetchone()[0]


# ── Tests ────────────────────────────────────────────────────────


@skip_if_no_pg
class TestUpsert:

    def test_first_insert_succeeds(self):
        """A new transaction_id inserts without error."""
        conn = psycopg2.connect(DSN)
        conn.autocommit = True
        cur = conn.cursor()

        _upsert_row(cur, "TXN_001")
        assert _count_rows(cur, "TXN_001") == 1

        cur.close()
        conn.close()

    def test_duplicate_silently_dropped(self):
        """Inserting the same transaction_id twice does not raise and keeps one row."""
        conn = psycopg2.connect(DSN)
        conn.autocommit = True
        cur = conn.cursor()

        _upsert_row(cur, "TXN_002")
        _upsert_row(cur, "TXN_002", amount=999.0, score=0.99)

        assert _count_rows(cur, "TXN_002") == 1

        # Original values are preserved (DO NOTHING, not DO UPDATE)
        cur.execute(
            f"SELECT transaction_amt, fraud_score FROM {TABLE} WHERE transaction_id = %s",
            ("TXN_002",),
        )
        amt, score = cur.fetchone()
        assert amt == 100.0
        assert score == 0.05

        cur.close()
        conn.close()

    def test_mixed_batch_only_new_rows_added(self):
        """A batch with both new and duplicate IDs inserts only the new ones."""
        conn = psycopg2.connect(DSN)
        conn.autocommit = True
        cur = conn.cursor()

        # Pre-insert two rows
        _upsert_row(cur, "TXN_010")
        _upsert_row(cur, "TXN_011")
        assert _count_rows(cur) == 2

        # Batch with 2 duplicates + 2 new
        for txn_id in ["TXN_010", "TXN_011", "TXN_012", "TXN_013"]:
            _upsert_row(cur, txn_id)

        assert _count_rows(cur) == 4

        cur.close()
        conn.close()

    def test_duplicate_without_upsert_raises(self):
        """Without ON CONFLICT, a duplicate causes an IntegrityError (proves the constraint works)."""
        conn = psycopg2.connect(DSN)
        conn.autocommit = True
        cur = conn.cursor()

        _insert_row(cur, "TXN_020")

        with pytest.raises(psycopg2.errors.UniqueViolation):
            _insert_row(cur, "TXN_020")

        cur.close()
        conn.close()

    def test_different_tables_are_independent(self):
        """The same transaction_id can exist in different routing tables."""
        conn = psycopg2.connect(DSN)
        conn.autocommit = True
        cur = conn.cursor()

        tables = ["transactions_approved", "transactions_pending_review", "transactions_rejected"]
        for table in tables:
            cur.execute(
                f"INSERT INTO {table} ({COLUMNS}) "
                f"VALUES (%s, %s, %s, %s, %s, %s, %s) "
                f"ON CONFLICT (transaction_id) DO NOTHING",
                ("TXN_030", 100.0, "W", "visa", "debit", 87.0, 0.5),
            )

        for table in tables:
            cur.execute(f"SELECT COUNT(*) FROM {table} WHERE transaction_id = 'TXN_030'")
            assert cur.fetchone()[0] == 1

        # Clean up non-default tables
        for table in ["transactions_pending_review", "transactions_rejected"]:
            cur.execute(f"TRUNCATE {table} RESTART IDENTITY")

        cur.close()
        conn.close()
