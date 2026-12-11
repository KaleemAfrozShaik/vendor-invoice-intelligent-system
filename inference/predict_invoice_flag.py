from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

try:
    from .validation import validate_input_dataframe
except ImportError:
    from validation import validate_input_dataframe

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "predict_flag_invoice.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

EXPECTED_FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "days_po_to_invoice",
    "total_item_quantity",
    "total_item_dollars",
    "avg_receiving_delay",
]

DOLLAR_MISMATCH_THRESHOLD = 5.0
RECEIVING_DELAY_THRESHOLD = 10.0


@lru_cache(maxsize=4)
def load_artifacts(model_path: Path = MODEL_PATH, scaler_path: Path = SCALER_PATH):
    """Load and cache the trained invoice risk classifier and feature scaler."""
    resolved_model = Path(model_path)
    resolved_scaler = Path(scaler_path)
    if not resolved_model.exists():
        raise FileNotFoundError(f"Model file not found at '{resolved_model}'.")
    if not resolved_scaler.exists():
        raise FileNotFoundError(f"Scaler file not found at '{resolved_scaler}'.")
    return joblib.load(resolved_model), joblib.load(resolved_scaler)


def get_feature_importances(model_path: Path = MODEL_PATH, scaler_path: Path = SCALER_PATH) -> pd.DataFrame:
    """Return feature importances from the trained Random Forest classifier."""
    model, _ = load_artifacts(Path(model_path), Path(scaler_path))
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])

    return (
        pd.DataFrame(
            {
                "feature": EXPECTED_FEATURES,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=True)
        .reset_index(drop=True)
    )


def predict_invoice_flag(
    input_data,
    model_path: Path = MODEL_PATH,
    scaler_path: Path = SCALER_PATH,
) -> pd.DataFrame:
    """Score vendor invoices using both the ML risk model and deterministic audit rules.

    Parameters
    ----------
    input_data : dict or pd.DataFrame
        Must include all 7 columns in `EXPECTED_FEATURES`.

    Returns
    -------
    pd.DataFrame
        Input data augmented with `Dollar_Mismatch`, `Quantity_Mismatch`,
        `ML_Predicted_Flag`, `Risk_Probability`, `Rule_Flag`, and combined
        `Predicted_Flag`.
    """
    model, scaler = load_artifacts(Path(model_path), Path(scaler_path))
    input_df = validate_input_dataframe(input_data, EXPECTED_FEATURES)

    non_negative_cols = [
        "invoice_quantity",
        "invoice_dollars",
        "Freight",
        "total_item_quantity",
        "total_item_dollars",
    ]
    if (input_df[non_negative_cols] < 0).any().any():
        raise ValueError("Quantities, dollar amounts, and freight must be non-negative.")

    ordered_features = input_df[EXPECTED_FEATURES]
    input_scaled = scaler.transform(ordered_features)

    ml_preds = model.predict(input_scaled).astype(int)
    if hasattr(model, "predict_proba"):
        risk_probs = model.predict_proba(input_scaled)[:, 1]
    else:
        risk_probs = ml_preds.astype(float)

    dollar_mismatch = (input_df["invoice_dollars"] - input_df["total_item_dollars"]).abs().round(2)
    quantity_mismatch = (input_df["invoice_quantity"] - input_df["total_item_quantity"]).abs()
    rule_flag = (
        (dollar_mismatch > DOLLAR_MISMATCH_THRESHOLD)
        | (input_df["avg_receiving_delay"] > RECEIVING_DELAY_THRESHOLD)
    ).astype(int)

    input_df["Dollar_Mismatch"] = dollar_mismatch
    input_df["Quantity_Mismatch"] = quantity_mismatch
    input_df["ML_Predicted_Flag"] = ml_preds
    input_df["Risk_Probability"] = pd.Series(risk_probs, index=input_df.index).round(4)
    input_df["Rule_Flag"] = rule_flag
    input_df["Predicted_Flag"] = ((ml_preds == 1) | (rule_flag == 1)).astype(int)

    return input_df


if __name__ == "__main__":
    sample_data = {
        "invoice_quantity": [100],
        "invoice_dollars": [10500],
        "Freight": [200],
        "days_po_to_invoice": [10],
        "total_item_quantity": [100],
        "total_item_dollars": [10500],
        "avg_receiving_delay": [5],
    }

    prediction = predict_invoice_flag(sample_data)
    print(prediction)
