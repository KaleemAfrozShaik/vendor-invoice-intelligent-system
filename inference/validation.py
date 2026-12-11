import numpy as np
import pandas as pd


def validate_input_dataframe(input_data, expected_features: list[str]) -> pd.DataFrame:
    """Convert input data to a DataFrame and validate required numeric feature columns."""
    if isinstance(input_data, pd.DataFrame):
        input_df = input_data.copy()
    else:
        input_df = pd.DataFrame(input_data)

    if input_df.empty:
        raise ValueError("Input data must contain at least one row.")

    missing = [col for col in expected_features if col not in input_df.columns]
    if missing:
        raise ValueError(f"Missing required feature column(s): {missing}")

    if input_df[expected_features].isnull().any().any():
        raise ValueError("Input features must not contain missing (NaN/None) values.")

    try:
        numeric_values = input_df[expected_features].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("All input feature values must be numeric.") from exc

    if not np.isfinite(numeric_values).all():
        raise ValueError("Input features must not contain NaN or infinite values.")

    return input_df
