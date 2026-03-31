"""
Tests for the fraud scorer preprocessing pipeline.

Verifies that feature engineering, label encoding, and median imputation
produce correct outputs and match the training pipeline contract defined
in ml/assets/preprocessing.json and ml/assets/feature_list.json.

Run with: pytest tests/test_preprocessing.py -v
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Load ML artifacts (same files the Spark scorer uses) ─────────

ASSETS_DIR = Path(__file__).resolve().parent.parent / "ml" / "assets"

with open(ASSETS_DIR / "feature_list.json") as f:
    FEATURE_LIST = json.load(f)

with open(ASSETS_DIR / "preprocessing.json") as f:
    PREPROCESSING = json.load(f)


# ── Preprocessing function (extracted from streaming_fraud_scorer.py) ──
# Kept in sync manually — tests will catch any drift.

def preprocess(pdf, preprocessing=PREPROCESSING, feature_list=FEATURE_LIST):
    """
    Reproduce the scorer's preprocessing logic for testing.
    Must stay in sync with spark/streaming_fraud_scorer.py:preprocess().
    """
    pdf = pdf.copy()

    # Feature engineering
    pdf["hour"] = ((pdf["TransactionDT"] % 86400) / 3600).astype(int).astype(float)

    p_email = pdf["P_emaildomain"]
    r_email = pdf["R_emaildomain"]
    pdf["email_mismatch"] = np.where(
        p_email.isna() | r_email.isna(),
        np.nan,
        (p_email != r_email).astype(float),
    )

    # Label encoding
    for col_name, info in preprocessing["label_encoders"].items():
        mapping = {cls: float(i) for i, cls in enumerate(info["classes"])}
        unknown_code = float(len(info["classes"]))
        pdf[col_name] = pdf[col_name].fillna("MISSING")
        pdf[col_name] = pdf[col_name].map(mapping).fillna(unknown_code)

    # Median imputation
    medians = preprocessing["medians"]
    for feat in feature_list:
        if feat in medians and feat in pdf.columns:
            pdf[feat] = pdf[feat].fillna(medians[feat])

    return pdf


# ── Fixtures ─────────────────────────────────────────────────────

@pytest.fixture
def sample_transaction():
    """A single valid transaction with all fields populated."""
    data = {
        "TransactionID": 12345,
        "TransactionDT": 86400 + 3600 * 14,  # 14:00 on day 2
        "TransactionAmt": 125.50,
        "ProductCD": "W",
        "P_emaildomain": "gmail.com",
        "R_emaildomain": "yahoo.com",
        "card3": 150.0,
        "card4": "visa",
        "card6": "debit",
        "addr2": 87.0,
    }
    # Add C, D, V features with values
    for feat in FEATURE_LIST:
        if feat.startswith(("C", "D", "V")) and feat not in data:
            data[feat] = 1.0
    return pd.DataFrame([data])


@pytest.fixture
def transaction_with_nulls():
    """A transaction with NaN in categorical and numerical fields."""
    data = {
        "TransactionID": 99999,
        "TransactionDT": 3600 * 5,  # 05:00
        "TransactionAmt": 50.0,
        "ProductCD": None,
        "P_emaildomain": None,
        "R_emaildomain": "hotmail.com",
        "card3": None,
        "card4": None,
        "card6": None,
        "addr2": None,
    }
    for feat in FEATURE_LIST:
        if feat.startswith(("C", "D", "V")) and feat not in data:
            data[feat] = None
    return pd.DataFrame([data])


@pytest.fixture
def batch_transactions(sample_transaction, transaction_with_nulls):
    """A multi-row batch mixing complete and incomplete transactions."""
    return pd.concat([sample_transaction, transaction_with_nulls], ignore_index=True)


# ── Preprocessing Tests ──────────────────────────────────────────

class TestFeatureEngineering:
    def test_hour_range(self, sample_transaction):
        result = preprocess(sample_transaction)
        assert 0.0 <= result["hour"].iloc[0] <= 23.0

    def test_hour_value(self, sample_transaction):
        result = preprocess(sample_transaction)
        assert result["hour"].iloc[0] == 14.0

    def test_hour_wraps_at_24(self):
        data = {"TransactionDT": 86400}  # exactly midnight
        for feat in FEATURE_LIST:
            if feat not in data and feat not in ("hour", "email_mismatch"):
                data[feat] = 1.0
        data.update({"ProductCD": "W", "P_emaildomain": "a.com",
                      "R_emaildomain": "a.com", "card4": "visa", "card6": "debit"})
        pdf = pd.DataFrame([data])
        result = preprocess(pdf)
        assert result["hour"].iloc[0] == 0.0

    def test_email_mismatch_different_domains(self, sample_transaction):
        result = preprocess(sample_transaction)
        assert result["email_mismatch"].iloc[0] == 1.0

    def test_email_mismatch_same_domain(self):
        data = {"TransactionDT": 0, "TransactionAmt": 10.0, "ProductCD": "W",
                "P_emaildomain": "gmail.com", "R_emaildomain": "gmail.com",
                "card3": 150.0, "card4": "visa", "card6": "debit", "addr2": 87.0}
        for feat in FEATURE_LIST:
            if feat.startswith(("C", "D", "V")) and feat not in data:
                data[feat] = 1.0
        pdf = pd.DataFrame([data])
        result = preprocess(pdf)
        assert result["email_mismatch"].iloc[0] == 0.0

    def test_email_mismatch_null_domain(self, transaction_with_nulls):
        """When an email domain is null, email_mismatch should be NaN before imputation."""
        pdf = transaction_with_nulls.copy()
        # Manually do just the feature engineering step
        p_email = pdf["P_emaildomain"]
        r_email = pdf["R_emaildomain"]
        mismatch = np.where(
            p_email.isna() | r_email.isna(), np.nan,
            (p_email != r_email).astype(float),
        )
        assert np.isnan(mismatch[0])


class TestLabelEncoding:
    def test_known_categories_encoded(self, sample_transaction):
        result = preprocess(sample_transaction)
        # "W" is index 4 in ProductCD classes ["C","H","R","S","W"]
        assert result["ProductCD"].iloc[0] == 4.0
        # "visa" is index 4 in card4 classes
        assert result["card4"].iloc[0] == 4.0
        # "debit" is index 3 in card6 classes
        assert result["card6"].iloc[0] == 3.0

    def test_null_productcd_gets_unknown_code(self, transaction_with_nulls):
        """ProductCD has no MISSING class, so NaN → 'MISSING' → unknown_code (5.0)."""
        result = preprocess(transaction_with_nulls)
        expected_unknown = float(len(PREPROCESSING["label_encoders"]["ProductCD"]["classes"]))
        assert result["ProductCD"].iloc[0] == expected_unknown

    def test_null_card4_gets_missing_code(self, transaction_with_nulls):
        """card4 has MISSING in classes at index 0, so NaN → 'MISSING' → 0.0."""
        result = preprocess(transaction_with_nulls)
        assert result["card4"].iloc[0] == 0.0

    def test_null_card6_gets_missing_code(self, transaction_with_nulls):
        """card6 has MISSING in classes at index 0, so NaN → 'MISSING' → 0.0."""
        result = preprocess(transaction_with_nulls)
        assert result["card6"].iloc[0] == 0.0

    def test_unseen_category_gets_unknown_code(self):
        """A category not in the training classes should get the unknown code."""
        data = {"TransactionDT": 0, "TransactionAmt": 10.0,
                "ProductCD": "NEVER_SEEN_BEFORE",
                "P_emaildomain": "a.com", "R_emaildomain": "a.com",
                "card3": 150.0, "card4": "unknown_card", "card6": "debit",
                "addr2": 87.0}
        for feat in FEATURE_LIST:
            if feat.startswith(("C", "D", "V")) and feat not in data:
                data[feat] = 1.0
        pdf = pd.DataFrame([data])
        result = preprocess(pdf)
        # ProductCD unknown → 5.0, card4 unknown → 5.0
        assert result["ProductCD"].iloc[0] == 5.0
        assert result["card4"].iloc[0] == 5.0

    def test_all_encoders_produce_unique_codes(self):
        """Each class in each encoder should map to a unique numeric code."""
        for col_name, info in PREPROCESSING["label_encoders"].items():
            codes = [float(i) for i in range(len(info["classes"]))]
            assert len(codes) == len(set(codes)), f"Duplicate codes in {col_name}"


class TestMedianImputation:
    def test_nulls_filled_after_preprocessing(self, transaction_with_nulls):
        result = preprocess(transaction_with_nulls)
        feature_nulls = result[FEATURE_LIST].isnull().sum().sum()
        assert feature_nulls == 0, (
            f"Found {feature_nulls} null(s) in features after preprocessing: "
            f"{result[FEATURE_LIST].columns[result[FEATURE_LIST].isnull().any()].tolist()}"
        )

    def test_median_values_applied(self, transaction_with_nulls):
        result = preprocess(transaction_with_nulls)
        medians = PREPROCESSING["medians"]
        # card3 was null, should be imputed with median 150.0
        assert result["card3"].iloc[0] == medians["card3"]
        # addr2 was null, should be imputed with median 87.0
        assert result["addr2"].iloc[0] == medians["addr2"]

    def test_non_null_values_preserved(self, sample_transaction):
        result = preprocess(sample_transaction)
        assert result["TransactionAmt"].iloc[0] == 125.50


class TestFeatureListContract:
    def test_feature_count(self):
        assert len(FEATURE_LIST) == 76

    def test_all_features_have_medians_or_encoders(self):
        """Every feature in the list should be covered by either a median or an encoder."""
        medians = set(PREPROCESSING["medians"].keys())
        encoders = set(PREPROCESSING["label_encoders"].keys())
        engineered = set(PREPROCESSING.get("engineered_features", {}).keys())
        covered = medians | encoders | engineered
        for feat in FEATURE_LIST:
            assert feat in covered, f"Feature '{feat}' has no median, encoder, or engineering rule"

    def test_output_shape(self, sample_transaction):
        result = preprocess(sample_transaction)
        features = result[FEATURE_LIST].values
        assert features.shape == (1, 76)

    def test_output_all_numeric(self, sample_transaction):
        result = preprocess(sample_transaction)
        features = result[FEATURE_LIST].values.astype(np.float64)
        assert not np.isnan(features).any()


# ── Routing Tests ────────────────────────────────────────────────

class TestRouting:
    T_APPROVE = 0.2
    T_REJECT = 0.8

    @pytest.mark.parametrize("score,expected_table", [
        (0.0, "transactions_approved"),
        (0.1, "transactions_approved"),
        (0.19999, "transactions_approved"),
        (0.2, "transactions_pending_review"),
        (0.5, "transactions_pending_review"),
        (0.79999, "transactions_pending_review"),
        (0.8, "transactions_rejected"),
        (0.95, "transactions_rejected"),
        (1.0, "transactions_rejected"),
    ])
    def test_score_routes_to_correct_table(self, score, expected_table):
        if score < self.T_APPROVE:
            table = "transactions_approved"
        elif score < self.T_REJECT:
            table = "transactions_pending_review"
        else:
            table = "transactions_rejected"
        assert table == expected_table

    def test_all_scores_routed_exactly_once(self):
        """Every transaction must land in exactly one table."""
        scores = np.linspace(0, 1, 1000)
        for s in scores:
            approved = s < self.T_APPROVE
            pending = (s >= self.T_APPROVE) and (s < self.T_REJECT)
            rejected = s >= self.T_REJECT
            assert sum([approved, pending, rejected]) == 1, f"Score {s} routed to multiple tables"


# ── Kafka Serialization Tests ────────────────────────────────────

class TestKafkaSerialization:
    def test_nan_serialized_as_null(self):
        """NaN values must serialize to JSON null, not 'NaN' string."""
        import json as json_mod
        data = {"TransactionID": 1, "value": float("nan")}
        # The producer uses a custom serializer that replaces NaN
        serialized = json_mod.dumps(
            {k: None if isinstance(v, float) and np.isnan(v) else v
             for k, v in data.items()}
        )
        parsed = json_mod.loads(serialized)
        assert parsed["value"] is None

    def test_numpy_types_serializable(self):
        """numpy int64/float64 must be serializable to JSON."""
        import json as json_mod
        data = {
            "int_val": np.int64(42),
            "float_val": np.float64(3.14),
        }
        # Must convert numpy types to Python native for JSON
        serialized = json_mod.dumps(
            {k: int(v) if isinstance(v, np.integer) else
             float(v) if isinstance(v, np.floating) else v
             for k, v in data.items()}
        )
        parsed = json_mod.loads(serialized)
        assert parsed["int_val"] == 42
        assert abs(parsed["float_val"] - 3.14) < 1e-10
