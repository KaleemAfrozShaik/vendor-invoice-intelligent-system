from contextlib import closing
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "inventory.db"


def load_vendor_invoice_data(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load vendor invoice data from the SQLite database."""
    db_file = Path(db_path)
    if not db_file.exists():
        raise FileNotFoundError(
            f"SQLite database not found at '{db_file}'. "
            "Place inventory.db inside the data/ directory before retraining."
        )

    query = "SELECT * FROM vendor_invoice"
    with closing(sqlite3.connect(db_file)) as conn:
        df = pd.read_sql_query(query, conn)
    return df


def prepare_features(df: pd.DataFrame):
    """Select clean feature matrix and target variable for freight cost prediction."""
    clean_df = df[["Dollars", "Freight"]].dropna()
    X = clean_df[["Dollars"]]
    y = clean_df["Freight"]
    return X, y


def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """Split dataset into train and test sets."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
