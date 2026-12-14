from contextlib import closing
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "inventory.db"

DOLLAR_MISMATCH_THRESHOLD = 5.0
QUANTITY_MISMATCH_THRESHOLD = 0
RECEIVING_DELAY_THRESHOLD = 10.0


def load_invoice_data(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load invoice-level and aggregated PO purchase metrics from SQLite."""
    db_file = Path(db_path)
    if not db_file.exists():
        raise FileNotFoundError(
            f"SQLite database not found at '{db_file}'. "
            "Place inventory.db inside the data/ directory before retraining."
        )

    query = """
        WITH purchase_agg AS (
            SELECT
                p.PONumber,
                COUNT(DISTINCT p.Brand) AS total_brands,
                SUM(p.Quantity) AS total_item_quantity,
                SUM(p.Dollars) AS total_item_dollars,
                AVG(julianday(p.ReceivingDate) - julianday(p.PODate)) AS avg_receiving_delay
            FROM purchases p
            GROUP BY p.PONumber
        )
        SELECT
            vi.PONumber,
            vi.Quantity AS invoice_quantity,
            vi.Dollars AS invoice_dollars,
            vi.Freight,
            (julianday(vi.PayDate) - julianday(vi.InvoiceDate)) AS days_to_pay,
            COALESCE(pa.total_brands, 0) AS total_brands,
            COALESCE(pa.total_item_quantity, 0) AS total_item_quantity,
            COALESCE(pa.total_item_dollars, 0.0) AS total_item_dollars,
            COALESCE(pa.avg_receiving_delay, 0.0) AS avg_receiving_delay
        FROM vendor_invoice vi
        LEFT JOIN purchase_agg pa
            ON vi.PONumber = pa.PONumber
    """
    with closing(sqlite3.connect(db_file)) as conn:
        df = pd.read_sql_query(query, conn)

    return df.fillna(0.0)


def create_invoice_risk_label(row) -> int:
    """Create a proxy risk label from accounting mismatch and receiving delay rules.

    Note: The source database has no ground-truth audit labels (`Approval` is empty),
    so this function generates a rule-based proxy target for baseline modeling.
    """
    invoice_dollars = float(row["invoice_dollars"])
    total_item_dollars = float(row["total_item_dollars"])
    avg_delay = float(row["avg_receiving_delay"])

    if round(abs(invoice_dollars - total_item_dollars), 2) > DOLLAR_MISMATCH_THRESHOLD:
        return 1
    if "invoice_quantity" in row and "total_item_quantity" in row:
        inv_qty = row["invoice_quantity"]
        item_qty = row["total_item_quantity"]
        if pd.notna(inv_qty) and pd.notna(item_qty):
            if abs(float(inv_qty) - float(item_qty)) > QUANTITY_MISMATCH_THRESHOLD:
                return 1
    if avg_delay > RECEIVING_DELAY_THRESHOLD:
        return 1
    return 0


def apply_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the binary `flag_invoice` target column to the invoice dataframe."""
    labeled = df.copy()
    labeled["flag_invoice"] = labeled.apply(create_invoice_risk_label, axis=1)
    return labeled


def split_data(df: pd.DataFrame, features: list[str], target: str, test_size: float = 0.2, random_state: int = 42):
    """Split feature matrix and target into stratified train and test sets when possible."""
    X = df[features]
    y = df[target]
    can_stratify = y.nunique() > 1 and int(y.value_counts().min()) >= 2 and int(len(y) * test_size) >= y.nunique()
    stratify = y if can_stratify else None
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )


def scale_features(X_train, X_test, scaler_path: str | Path):
    """Fit a StandardScaler on training features and persist it for inference."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, scaler_path)
    return X_train_scaled, X_test_scaled
