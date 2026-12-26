"""Sample client script to test the SuperStore profitability prediction API."""

from __future__ import annotations

import os

import requests

URL = os.environ.get("PREDICT_URL", "http://localhost:9696/predict")

sample_orders = [
    {
        "name": "low-discount-office-supplies",
        "payload": {
            "segment": "home_office",
            "category": "office_supplies",
            "subcategory": "paper",
            "region": "south",
            "state": "alabama",
            "manufactory": "xerox",
            "quantity": 2,
            "sales": 25.92,
            "discount": 0.0,
            "order_month": 5,
            "ship_delay_days": 3,
        },
    },
    {
        "name": "high-discount-furniture",
        "payload": {
            "segment": "consumer",
            "category": "furniture",
            "subcategory": "tables",
            "region": "central",
            "state": "texas",
            "manufactory": "hon",
            "quantity": 4,
            "sales": 420.0,
            "discount": 0.45,
            "order_month": 11,
            "ship_delay_days": 5,
        },
    },
]


def main() -> None:
    for item in sample_orders:
        try:
            response = requests.post(URL, json=item["payload"], timeout=10)
            response.raise_for_status()
            data = response.json()
            label = "profitable" if data.get("profit") else "not profitable"
            print(
                f"[{item['name']}] -> {label} "
                f"(probability={data.get('profit_probability'):.3f}, "
                f"threshold={data.get('threshold')})"
            )
        except requests.exceptions.RequestException as exc:
            print(f"[{item['name']}] Request error: {exc}")
        except ValueError as exc:
            print(f"[{item['name']}] Invalid JSON response: {exc}")


if __name__ == "__main__":
    main()
