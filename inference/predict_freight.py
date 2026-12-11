from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

try:
    from .validation import validate_input_dataframe
except ImportError:
    from validation import validate_input_dataframe

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "predict_freight_model.pkl"
EXPECTED_FEATURES = ["Dollars"]


@lru_cache(maxsize=4)
def load_model(model_path: Path = MODEL_PATH):
    """Load and cache the trained freight cost prediction model."""
    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Model file not found at '{resolved}'.")
    return joblib.load(resolved)


def predict_freight_cost(input_data, model_path: Path = MODEL_PATH) -> pd.DataFrame:
    """Predict freight cost for vendor invoices.

    Parameters
    ----------
    input_data : dict or pd.DataFrame
        Must contain the column `Dollars`.

    Returns
    -------
    pd.DataFrame
        Copy of input data with `Predicted_Freight` column rounded to 2 decimals.
    """
    model = load_model(Path(model_path))
    input_df = validate_input_dataframe(input_data, EXPECTED_FEATURES)

    if (input_df["Dollars"] < 0).any():
        raise ValueError("Invoice 'Dollars' must be non-negative.")

    preds = model.predict(input_df[EXPECTED_FEATURES])
    input_df["Predicted_Freight"] = pd.Series(preds, index=input_df.index).clip(lower=0.0).round(2)

    return input_df


if __name__ == "__main__":
    sample_data = {
        "Dollars": [10500, 9000, 3000, 200]
    }
    prediction = predict_freight_cost(sample_data)
    print(prediction)
