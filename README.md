# Vendor Invoice Intelligent System

An end-to-end machine learning and accounting-reconciliation application (`Python`, `scikit-learn`, `SQLite`, `Plotly`, `Streamlit`) for analyzing vendor purchase-order (PO) invoices across two workflows:

1. **Freight Cost Prediction:** Predicts expected freight cost from invoice dollar value (`LinearRegression`) and plots the cost curve.
2. **Invoice Risk Detection:** Combines a `RandomForestClassifier` (with `StandardScaler`) risk score with deterministic PO-reconciliation rules (invoice vs. item dollar mismatch `> $5`, quantity mismatch `> 0`, average receiving delay `> 10` days, or anomalous freight relative to expected freight and invoice value).

## End-to-End Flow

```text
SQLite (data/inventory.db)
  ├── freight_cost_prediction/ ──► models/predict_freight_model.pkl ──► inference/predict_freight.py ──┐
  └── invoice_flagging/        ──► models/scaler.pkl + predict_flag_invoice.pkl                       ├──► app.py
                                                                      ──► inference/predict_invoice_flag.py ──┘
```

## Project Structure

- `app.py`: Streamlit web portal (`Vendor Invoice Intelligent Portal`).
- `.streamlit/config.toml`: Streamlit UI configuration (`gatherUsageStats = false`).
- `freight_cost_prediction/`: Data preprocessing, evaluation (with 5-fold CV), and training pipeline for freight regression.
- `invoice_flagging/`: SQL ETL (`vendor_invoice` + aggregated `purchases`), proxy-label generation, evaluation, and training pipeline for invoice risk classification.
- `inference/`: Cached, input-validated inference wrappers (`predict_freight.py`, `predict_invoice_flag.py`, `validation.py`).
- `models/`: Pre-trained serialized artifacts (`predict_freight_model.pkl`, `predict_flag_invoice.pkl`, `scaler.pkl`).
- `notebooks/`: Exploratory analysis and model prototyping notebooks (`Predicting Freight Cost.ipynb`, `Invoice Flagging.ipynb`).
- `tests/`: Automated unit, pipeline, and Streamlit UI integration tests (`unittest` + `AppTest`).
- `data/`: Directory for local `inventory.db` (ignored in version control).

## Setup & Running the App

1. **Clone the repository:**
   ```bash
   git clone https://github.com/KaleemAfrozShaik/vendor-invoice-intelligent-system.git
   cd vendor-invoice-intelligent-system
   ```
2. **Create and activate a virtual environment** (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the Streamlit portal:**
   ```bash
   streamlit run app.py
   ```
   This starts the **Vendor Invoice Intelligent Portal** at `http://localhost:8501`.

## Running Tests

Run the automated test suite (inference validation, synthetic SQLite pipeline retraining, and Streamlit UI tests — 18 tests total):
```bash
python -m unittest discover -s tests -v
```

## Retraining the Models (Optional)

Retraining requires the source SQLite database at `data/inventory.db` containing the `vendor_invoice` and `purchases` tables.

- **Freight Cost Prediction:**
  ```bash
  python -m freight_cost_prediction.train
  ```
- **Invoice Risk Detection:**
  ```bash
  python -m invoice_flagging.train
  ```

### Modeling Note
In the source database, the `vendor_invoice.Approval` column does not contain binary audit pass/fail ground-truth labels (most rows are `NULL`, with a subset listing a single approver name). Consequently, `invoice_flagging` derives a rule-based proxy target (`|invoice_dollars - total_item_dollars| > 5`, `|invoice_quantity - total_item_quantity| > 0`, or `avg_receiving_delay > 10`) for training the classifier, while `inference/predict_invoice_flag.py` runs both the ML risk classifier and explicit deterministic reconciliation checks (`Predicted_Flag = ML_Predicted_Flag | Rule_Flag`, adding freight anomaly detection against expected freight and invoice value) so accounting discrepancies are never missed.
