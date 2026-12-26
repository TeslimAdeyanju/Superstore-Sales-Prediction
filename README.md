# 📊 SuperStore Order Profitability Analysis & Classification

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-red.svg)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20API-green.svg)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-Container-blue.svg)](https://www.docker.com/)

**A retail financial analytics and machine learning project that predicts whether a SuperStore order will be profitable (`profit > 0`) from pre-order attributes, paired with a validated Flask + Gunicorn REST API and Docker deployment.**

![Superstore Sales Prediction project workflow and overview](a_clean_flat_infographic_style_diagram_on_a_whit%20%281%29.png)

> **Visual note:** The infographic illustrates the high-level workflow. Verified, leak-free temporal holdout metrics and production API usage are documented below; historical unverified claims are archived in [`docs/legacy-readme.md`](docs/legacy-readme.md).

---

## 👨‍💼 Author & Contact

**Teslim Uthman Adeyanju**  
📧 **Email:** [info@adeyanjuteslim.co.uk](mailto:info@adeyanjuteslim.co.uk)  
💼 **LinkedIn:** [linkedin.com/in/adeyanjuteslimuthman](https://www.linkedin.com/in/adeyanjuteslimuthman)  
🌐 **Website:** [adeyanjuteslim.co.uk](https://adeyanjuteslim.co.uk)  
🐙 **GitHub:** [github.com/TeslimAdeyanju](https://github.com/TeslimAdeyanju)  

---

## 🎯 Project Overview & Scope

Retail managers need to identify unprofitable orders (such as aggressive discounts on low-margin categories) *before* order approval or fulfillment. Using `dataset.csv` (9,994 SuperStore transactions across 2019–2022), this project provides exploratory financial analysis, leak-free predictive modeling, and a containerized prediction service.

**Scope clarification:** The classifier predicts **binary order profitability** (`profit > 0`), rather than dollar revenue forecasting.

### 🔑 Key Improvements & Engineering Highlights
- **Leak-Free Feature Contract**: [`deployment_note/features.py`](deployment_note/features.py) defines one shared preprocessing pipeline used identically by training, notebook modeling, and Flask inference. Post-outcome fields (`profit`, `profit_margin`) and high-cardinality identifiers (`order_id`, `customer`, `product_name`) are excluded.
- **Temporal Holdout Validation**: Models are trained and tuned via 5-fold stratified CV on `2019–2021` orders (`6,682` rows) and evaluated out-of-time on `2022` (`3,312` rows).
- **Model Comparison**: Benchmarks regularized Logistic Regression against Random Forest and HistGradientBoostingClassifier.
- **Validated API & Automated Tests**: Flask + Gunicorn service (`GET /health`, `POST /predict`) with schema/range validation, matching Docker dependencies, `pytest` suite, and GitHub Actions CI.

---

## 📈 Model Performance (2022 Temporal Holdout, Leak-Free)

| Model | 5-Fold CV ROC-AUC (< 2022) | Test ROC-AUC (2022) | Test PR-AUC (2022) | Test Accuracy | Test F1 |
|-------|-----------------------------|---------------------|--------------------|---------------|---------|
| **Logistic Regression (`C=10`)** | 0.9857 | 0.9888 | 0.9972 | 96.1% *(at threshold 0.44)* | 0.9764 |
| **Random Forest** | 0.9853 | 0.9899 | 0.9975 | 95.4% *(at threshold 0.50)* | 0.9719 |
| **HistGradientBoosting** | 0.9874 | 0.9914 | 0.9979 | 96.4% *(at threshold 0.50)* | 0.9778 |

> **Threshold Selection:** Because ~80.6% of orders are profitable, the production Logistic Regression model uses an out-of-fold macro-F1 optimal threshold of **`0.44`** to balance precision and recall across both profitable (`99%` recall) and unprofitable (`84%` recall) transactions.

---

## 📁 Project Structure

```text
.
├── sales-forecasting-with-logistic-regression.ipynb  # EDA, modeling, evaluation & insights
├── dataset.csv                                       # SuperStore transactions (9,994 rows)
├── requirements.txt                                  # Full project & notebook dependencies
├── README.md                                         # Project documentation
├── docs/
│   └── legacy-readme.md                              # Archived historical README
├── deployment_note/
│   ├── features.py                                   # Shared feature engineering & payload validation
│   ├── train.py                                      # Leak-free training, temporal eval & model export
│   ├── predict.py                                    # Flask + Gunicorn API (/health, /predict)
│   ├── predict-test.py                               # Sample API client verification script
│   ├── requirements.txt                              # Minimal API container dependencies
│   ├── Pipfile                                       # Pipenv specification (Python 3.12)
│   └── Dockerfile                                    # Python 3.12-slim container configuration
├── tests/
│   └── test_pipeline.py                              # Unit & integration tests (features, train, API)
└── .github/workflows/
    └── ci.yml                                        # Automated pytest workflow
```

---

## 🚀 Getting Started

### 1. Set Up Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Notebook

```bash
jupyter notebook sales-forecasting-with-logistic-regression.ipynb
```

### 3. Train the Production Model

```bash
python deployment_note/train.py
```

This runs 5-fold stratified CV on `< 2022`, evaluates the `2022` temporal holdout, refits the scikit-learn `Pipeline` on all records, and writes `deployment_note/model.bin`.

### 4. Run Automated Tests

```bash
pytest -v
```

---

## 🎯 Model Deployment

### Local API Server

```bash
python deployment_note/train.py
cd deployment_note
gunicorn --bind=0.0.0.0:9696 predict:app
```

In another terminal, verify `/health` and `/predict`:

```bash
curl http://localhost:9696/health

curl -X POST http://localhost:9696/predict \
     -H "Content-Type: application/json" \
     -d '{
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
       "ship_delay_days": 3
     }'
```

Or run the sample client script:

```bash
python deployment_note/predict-test.py
```

### Example API Response

```json
{
  "profit_probability": 0.999993,
  "profit": true,
  "threshold": 0.44
}
```

### Docker Deployment

Build `deployment_note/model.bin` first, then build and run the container:

```bash
python deployment_note/train.py
cd deployment_note
docker build -t superstore-profit-predictor .
docker run -p 9696:9696 superstore-profit-predictor
```

---

## 📄 License

This project is released under the MIT License.
