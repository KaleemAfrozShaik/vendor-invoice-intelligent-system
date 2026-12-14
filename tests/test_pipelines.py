from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path

from freight_cost_prediction.data_preprocessing import load_vendor_invoice_data
from freight_cost_prediction.train import main as train_freight_main
from invoice_flagging.data_preprocessing import (
    apply_labels,
    create_invoice_risk_label,
    load_invoice_data,
)
from invoice_flagging.train import main as train_flagging_main


def _create_synthetic_db(db_path: Path):
    """Create a small synthetic SQLite database matching the production schema."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE vendor_invoice (
                VendorNumber INTEGER,
                VendorName TEXT,
                InvoiceDate TEXT,
                PONumber INTEGER,
                PODate TEXT,
                PayDate TEXT,
                Quantity INTEGER,
                Dollars REAL,
                Freight REAL,
                Approval TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE purchases (
                InventoryId TEXT,
                Store INTEGER,
                Brand INTEGER,
                Description TEXT,
                Size TEXT,
                VendorNumber INTEGER,
                VendorName TEXT,
                PONumber INTEGER,
                PODate TEXT,
                ReceivingDate TEXT,
                InvoiceDate TEXT,
                PayDate TEXT,
                PurchasePrice REAL,
                Quantity INTEGER,
                Dollars REAL,
                Classification INTEGER
            )
            """
        )

        invoices = []
        purchases = []
        for idx in range(20):
            po = 9000 + idx
            qty = 100 * (idx + 1)
            dollars = float(qty * 10)
            freight = round(5.0 + 0.005 * dollars, 2)
            # Alternate normal vs mismatched / delayed POs
            item_dollars = dollars if idx % 2 == 0 else dollars - 250.0
            recv_date = "2024-01-06" if idx % 3 != 0 else "2024-01-20"

            invoices.append(
                (100, "VENDOR A", "2024-01-15", po, "2024-01-01", "2024-02-15", qty, dollars, freight, None)
            )
            # Leave final PO without matching purchase rows to test LEFT JOIN NULL safety
            if idx < 19:
                purchases.append(
                    ("INV_1", 1, 10 + idx, "Item", "750mL", 100, "VENDOR A", po, "2024-01-01", recv_date, "2024-01-15", "2024-02-15", 10.0, qty, item_dollars, 1)
                )

        conn.executemany("INSERT INTO vendor_invoice VALUES (?,?,?,?,?,?,?,?,?,?)", invoices)
        conn.executemany("INSERT INTO purchases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", purchases)
        conn.commit()


class TestTrainingPipelines(unittest.TestCase):
    def test_missing_database_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nonexistent_inventory.db"
            with self.assertRaises(FileNotFoundError):
                load_vendor_invoice_data(missing)
            with self.assertRaises(FileNotFoundError):
                load_invoice_data(missing)

    def test_create_invoice_risk_label_thresholds(self):
        normal = {"invoice_dollars": 100.0, "total_item_dollars": 96.0, "avg_receiving_delay": 10.0}
        mismatch = {"invoice_dollars": 100.0, "total_item_dollars": 94.0, "avg_receiving_delay": 5.0}
        qty_mismatch = {
            "invoice_dollars": 100.0,
            "total_item_dollars": 100.0,
            "invoice_quantity": 11,
            "total_item_quantity": 10,
            "avg_receiving_delay": 5.0,
        }
        delayed = {"invoice_dollars": 100.0, "total_item_dollars": 100.0, "avg_receiving_delay": 10.1}

        self.assertEqual(create_invoice_risk_label(normal), 0)
        self.assertEqual(create_invoice_risk_label(mismatch), 1)
        self.assertEqual(create_invoice_risk_label(qty_mismatch), 1)
        self.assertEqual(create_invoice_risk_label(delayed), 1)

    def test_end_to_end_training_on_synthetic_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "inventory.db"
            model_dir = tmp_path / "models"
            _create_synthetic_db(db_path)

            invoice_df = load_invoice_data(db_path)
            self.assertFalse(invoice_df.isnull().any().any())
            labeled = apply_labels(invoice_df)
            self.assertIn("flag_invoice", labeled.columns)

            _, freight_model_path = train_freight_main(db_path=db_path, model_dir=model_dir)
            _, flag_model_path = train_flagging_main(db_path=db_path, model_dir=model_dir)

            self.assertTrue(freight_model_path.exists())
            self.assertTrue(flag_model_path.exists())
            self.assertTrue((model_dir / "scaler.pkl").exists())


if __name__ == "__main__":
    unittest.main()
