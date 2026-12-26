"""Shared feature engineering and input validation for SuperStore profit prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

NUMERICAL_FEATURES: list[str] = [
    "quantity",
    "sales",
    "discount",
    "unit_price",
    "discount_amount",
    "order_month",
    "order_dayofweek",
    "ship_delay_days",
]

CATEGORICAL_FEATURES: list[str] = [
    "segment",
    "category",
    "subcategory",
    "region",
    "state",
    "manufactory",
]

FEATURE_COLUMNS: list[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

REQUIRED_API_FIELDS: tuple[str, ...] = (
    "segment",
    "category",
    "subcategory",
    "region",
    "state",
    "quantity",
    "sales",
    "discount",
)

DEFAULT_THRESHOLD: float = 0.5


def normalize_text(value: Any) -> str:
    """Normalize a categorical string to lowercase snake_case."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    text = str(value).strip().lower().replace(" ", "_")
    return text if text else "unknown"


def _normalize_text_series(series: pd.Series) -> pd.Series:
    """Vectorized categorical normalization matching normalize_text."""
    return (
        series.fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .replace("", "unknown")
    )


def prepare_target(df: pd.DataFrame) -> pd.Series:
    """Convert raw profit amounts into a binary profitability target (1 = profit > 0)."""
    if "profit" not in df.columns:
        raise ValueError("Dataset must contain a 'profit' column to construct the target.")
    return (pd.to_numeric(df["profit"], errors="raise") > 0).astype(int)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build leak-free pre-order features from raw SuperStore rows or API payloads.

    Excludes post-outcome fields such as `profit`, `profit_margin`, and high-leakage
    identifiers (`order_id`) so training and inference share one exact feature contract.
    """
    data = df.copy()
    # Strip any UTF-8 BOM or whitespace from column headers
    data.columns = [str(c).lstrip("\ufeff").strip().lower() for c in data.columns]

    if "order_date" in data.columns:
        order_dt = pd.to_datetime(data["order_date"], errors="raise")
        if "order_month" not in data.columns:
            data["order_month"] = order_dt.dt.month
        if "order_dayofweek" not in data.columns:
            data["order_dayofweek"] = order_dt.dt.day_of_week
    else:
        order_dt = None

    if "ship_delay_days" not in data.columns:
        if order_dt is not None and "ship_date" in data.columns:
            ship_dt = pd.to_datetime(data["ship_date"], errors="raise")
            data["ship_delay_days"] = (ship_dt - order_dt).dt.days.clip(lower=0)
        else:
            data["ship_delay_days"] = 4

    if "order_month" not in data.columns:
        data["order_month"] = 6
    if "order_dayofweek" not in data.columns:
        data["order_dayofweek"] = 0

    if "manufactory" not in data.columns:
        data["manufactory"] = "unknown"

    missing = [col for col in ("quantity", "sales", "discount") if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required numeric columns: {missing}")

    data["quantity"] = pd.to_numeric(data["quantity"], errors="raise").astype(float)
    data["sales"] = pd.to_numeric(data["sales"], errors="raise").astype(float)
    data["discount"] = pd.to_numeric(data["discount"], errors="raise").astype(float)
    data["order_month"] = pd.to_numeric(data["order_month"], errors="raise").astype(float)
    data["order_dayofweek"] = pd.to_numeric(data["order_dayofweek"], errors="raise").astype(float)
    data["ship_delay_days"] = pd.to_numeric(data["ship_delay_days"], errors="raise").astype(float)

    data["unit_price"] = data["sales"] / data["quantity"].clip(lower=1.0)
    data["discount_amount"] = data["sales"] * data["discount"]

    for col in CATEGORICAL_FEATURES:
        if col not in data.columns:
            data[col] = "unknown"
        else:
            data[col] = _normalize_text_series(data[col])

    return data[FEATURE_COLUMNS]


def validate_order_payload(payload: Any) -> dict[str, Any]:
    """Validate and coerce a single JSON order payload for inference."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    missing = [field for field in REQUIRED_API_FIELDS if field not in payload or payload[field] is None]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    cleaned: dict[str, Any] = dict(payload)

    for num_field in ("quantity", "sales", "discount"):
        try:
            val = float(payload[num_field])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{num_field}' must be a valid number.") from exc
        if not np.isfinite(val):
            raise ValueError(f"Field '{num_field}' must be finite.")
        cleaned[num_field] = val

    if cleaned["quantity"] <= 0:
        raise ValueError("Field 'quantity' must be greater than 0.")
    if cleaned["sales"] <= 0:
        raise ValueError("Field 'sales' must be greater than 0.")
    if not 0.0 <= cleaned["discount"] <= 1.0:
        raise ValueError("Field 'discount' must be between 0.0 and 1.0.")

    if "order_month" in cleaned and cleaned["order_month"] is not None:
        try:
            month = int(cleaned["order_month"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Field 'order_month' must be an integer between 1 and 12.") from exc
        if not 1 <= month <= 12:
            raise ValueError("Field 'order_month' must be between 1 and 12.")
        cleaned["order_month"] = month

    if "ship_delay_days" in cleaned and cleaned["ship_delay_days"] is not None:
        try:
            delay = float(cleaned["ship_delay_days"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Field 'ship_delay_days' must be a number >= 0.") from exc
        if delay < 0:
            raise ValueError("Field 'ship_delay_days' must be >= 0.")
        cleaned["ship_delay_days"] = delay

    for date_field in ("order_date", "ship_date"):
        if date_field in cleaned and cleaned[date_field] is not None:
            try:
                pd.to_datetime(cleaned[date_field], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Field '{date_field}' is not a valid date.") from exc

    return cleaned
