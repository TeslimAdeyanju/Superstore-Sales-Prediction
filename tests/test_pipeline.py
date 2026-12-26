"""Tests for SuperStore feature engineering, training pipeline, and Flask API."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment_note"
sys.path.insert(0, str(DEPLOYMENT_DIR))

from features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    prepare_features,
    prepare_target,
    validate_order_payload,
)
from predict import create_app  # noqa: E402
from train import train_and_evaluate  # noqa: E402


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "\ufefforder_id": "US-2022-001",
                "order_date": "2022-05-10",
                "ship_date": "2022-05-13",
                "customer": "Jane Doe",
                "manufactory": "Xerox",
                "product_name": "Paper Pack",
                "segment": "Home Office",
                "category": "Office Supplies",
                "subcategory": "Paper",
                "region": "South",
                "state": "Alabama",
                "quantity": 2,
                "sales": 40.0,
                "discount": 0.1,
                "profit": 12.0,
                "profit_margin": 0.3,
            },
            {
                "\ufefforder_id": "US-2022-002",
                "order_date": "2022-11-18",
                "ship_date": "2022-11-23",
                "customer": "John Smith",
                "manufactory": "Hon",
                "product_name": "Conference Table",
                "segment": "Consumer",
                "category": "Furniture",
                "subcategory": "Tables",
                "region": "Central",
                "state": "Texas",
                "quantity": 4,
                "sales": 400.0,
                "discount": 0.5,
                "profit": -80.0,
                "profit_margin": -0.2,
            },
        ]
    )


def test_prepare_features_excludes_leakage_and_normalizes():
    df = _sample_df()
    X = prepare_features(df)

    assert list(X.columns) == FEATURE_COLUMNS
    assert "profit" not in X.columns
    assert "profit_margin" not in X.columns
    assert "order_id" not in X.columns

    assert X.loc[0, "segment"] == "home_office"
    assert X.loc[0, "category"] == "office_supplies"
    assert X.loc[0, "unit_price"] == pytest.approx(20.0)
    assert X.loc[0, "discount_amount"] == pytest.approx(4.0)
    assert X.loc[0, "ship_delay_days"] == pytest.approx(3.0)
    assert len(NUMERICAL_FEATURES) + len(CATEGORICAL_FEATURES) == len(FEATURE_COLUMNS)


def test_prepare_target_binary_mapping():
    df = _sample_df()
    y = prepare_target(df)
    assert list(y) == [1, 0]


@pytest.mark.parametrize(
    "bad_payload",
    [
        "not-a-dict",
        {"segment": "consumer"},
        {
            "segment": "consumer",
            "category": "furniture",
            "subcategory": "tables",
            "region": "west",
            "state": "california",
            "quantity": 0,
            "sales": 100.0,
            "discount": 0.1,
        },
        {
            "segment": "consumer",
            "category": "furniture",
            "subcategory": "tables",
            "region": "west",
            "state": "california",
            "quantity": 2,
            "sales": 100.0,
            "discount": 1.5,
        },
    ],
)
def test_validate_order_payload_rejects_invalid_inputs(bad_payload):
    with pytest.raises(ValueError):
        validate_order_payload(bad_payload)


def test_training_and_flask_api_end_to_end(tmp_path: Path):
    model_path = tmp_path / "test_model.bin"
    artifact = train_and_evaluate(
        data_path=PROJECT_ROOT / "dataset.csv",
        output_path=model_path,
    )
    assert model_path.exists()
    assert artifact["metrics"]["test_roc_auc"] > 0.95

    app = create_app(model_path=model_path)
    client = app.test_client()

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["status"] == "ok"

    # Low-discount office supplies order (intentionally unnormalized casing/spaces)
    resp_pos = client.post(
        "/predict",
        json={
            "segment": "Home Office",
            "category": "Office Supplies",
            "subcategory": "Paper",
            "region": "South",
            "state": "Alabama",
            "manufactory": "Xerox",
            "quantity": 2,
            "sales": 25.92,
            "discount": 0.0,
            "order_month": 5,
            "ship_delay_days": 3,
        },
    )
    assert resp_pos.status_code == 200
    body_pos = resp_pos.get_json()
    assert body_pos["profit"] is True
    assert 0.5 <= body_pos["profit_probability"] <= 1.0

    # High-discount furniture order
    resp_neg = client.post(
        "/predict",
        json={
            "segment": "consumer",
            "category": "furniture",
            "subcategory": "tables",
            "region": "central",
            "state": "texas",
            "quantity": 4,
            "sales": 420.0,
            "discount": 0.45,
        },
    )
    assert resp_neg.status_code == 200
    assert resp_neg.get_json()["profit"] is False

    # Missing fields -> HTTP 400
    resp_bad = client.post("/predict", json={"segment": "consumer"})
    assert resp_bad.status_code == 400
    assert "error" in resp_bad.get_json()
